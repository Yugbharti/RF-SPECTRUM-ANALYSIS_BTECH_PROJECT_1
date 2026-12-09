import os
from collections.abc import Generator
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from alembic import command
from app.core.config import settings
from app.database import session as db_session


def _get_test_db_url() -> str:
    test_url = (settings.test_database_url or os.environ.get("TEST_DATABASE_URL") or "").strip()
    if not test_url:
        raise RuntimeError(
            "TEST_DATABASE_URL is not set. Configure TEST_DATABASE_URL in .env "
            "(separate from DATABASE_URL) before running tests."
        )
    if test_url == settings.database_url.strip():
        raise RuntimeError("Refusing to run tests: TEST_DATABASE_URL must NOT equal DATABASE_URL.")
    return test_url


@pytest.fixture(scope="session", autouse=True)
def _setup_test_database(tmp_path_factory: pytest.TempPathFactory) -> Generator[None, None, None]:
    test_url = _get_test_db_url()

    # Point Alembic and app session at the test database
    os.environ["ALEMBIC_DATABASE_URL"] = test_url
    alembic_cfg = Config(str(settings.base_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(settings.base_dir / "alembic"))
    command.upgrade(alembic_cfg, "head")

    test_engine = db_session.create_db_engine(test_url)
    test_session_local = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)

    orig_engine = db_session.engine
    orig_session_local = db_session.SessionLocal
    orig_data_dir = settings.data_dir

    db_session.engine = test_engine
    db_session.SessionLocal = test_session_local
    settings.data_dir = Path(tmp_path_factory.mktemp("rfsi_test_data"))
    settings.ensure_data_dirs()

    try:
        yield
    finally:
        with test_engine.begin() as conn:
            conn.execute(
                text("TRUNCATE TABLE analyses, model_runs, signals RESTART IDENTITY CASCADE")
            )
        test_engine.dispose()
        db_session.engine = orig_engine
        db_session.SessionLocal = orig_session_local
        settings.data_dir = orig_data_dir
        os.environ.pop("ALEMBIC_DATABASE_URL", None)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
