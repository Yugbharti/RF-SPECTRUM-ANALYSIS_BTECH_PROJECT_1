from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """SQLAlchemy 2.0 declarative base."""


def normalize_postgres_url(url: str) -> str:
    """Ensure postgres:// or postgresql:// URLs use the psycopg 3 driver."""
    stripped = url.strip()
    if stripped.startswith("postgres://"):
        return "postgresql+psycopg://" + stripped[len("postgres://") :]
    if stripped.startswith("postgresql://"):
        return "postgresql+psycopg://" + stripped[len("postgresql://") :]
    return stripped


def create_db_engine(database_url: str | None = None) -> Engine:
    raw_url = (database_url if database_url is not None else settings.database_url).strip()
    if not raw_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Configure DATABASE_URL in .env "
            "(e.g. postgresql+psycopg://rfsi:password@localhost:5432/rfsi). "
            "SQLite fallback is disabled."
        )
    if raw_url.startswith("sqlite"):
        raise RuntimeError("SQLite URLs are not supported. Configure a PostgreSQL DATABASE_URL.")
    url = normalize_postgres_url(raw_url)
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=5,
        max_overflow=10,
    )


def _init_engine_and_session() -> tuple[Engine | None, sessionmaker[Session] | None]:
    if not settings.database_url.strip():
        return None, None
    eng = create_db_engine(settings.database_url)
    sess = sessionmaker(bind=eng, autoflush=False, expire_on_commit=False)
    return eng, sess


engine, SessionLocal = _init_engine_and_session()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    if SessionLocal is None:
        raise RuntimeError("Database is not configured. Set DATABASE_URL in .env.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def verify_database_connection(eng: Engine | None = None) -> str | None:
    """
    Verify PostgreSQL is reachable and return current Alembic revision if present.
    Raises RuntimeError with a clear message if unreachable.
    """
    target_engine = eng or engine
    if target_engine is None:
        raise RuntimeError(
            "DATABASE_URL is missing. Set DATABASE_URL in .env and start PostgreSQL."
        )
    try:
        with target_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            has_alembic = conn.execute(
                text("SELECT to_regclass('public.alembic_version')")
            ).scalar()
            if has_alembic:
                rev = conn.execute(text("SELECT version_num FROM alembic_version LIMIT 1")).scalar()
                return str(rev) if rev else None
            return None
    except Exception as exc:
        raise RuntimeError(
            f"Unable to connect to PostgreSQL database: {exc}. "
            "Ensure PostgreSQL is running (e.g. `docker compose up -d db`) "
            "and migrations are applied (`make db-upgrade`)."
        ) from exc
