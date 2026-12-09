# DATABASE.md — Persistent Database Setup

> Companion to `AGENT.md`. **This file replaces every SQLite instruction in `AGENT.md`** (Sections 0, 6.5 and Phase 2). The agent must update `AGENT.md` and `PROGRESS.md` accordingly (see Section 12).

---

## 1. Decision

| | Before | Now |
|---|---|---|
| Database | SQLite file in `backend/storage/app.db` | **PostgreSQL** (free, open source, runs locally) |
| Migrations | `create_all()` on startup | **Alembic** migrations |
| Driver | built-in | **psycopg 3** |
| Signal files | `backend/storage/uploads/` | Persistent data folder **outside the repo** (`DATA_DIR`) |
| Backups | none | Scripted `pg_dump` backups + file backup |

**Why PostgreSQL:** it is a real server database with transactions, constraints, JSONB columns, proper indexing, concurrent access, and reliable crash recovery. Data survives restarts, code changes, and re-cloning the repo, because it lives in a database volume that nothing in the app deletes.

**Cost:** zero. No cloud account is required.

---

## 2. What "stored for a long time" means here

Rules the agent must implement and never violate:

1. **No automatic deletion.** No TTL, no cleanup jobs, no "clear on startup". Data is removed only when the user explicitly deletes it.
2. **Soft delete first.** `DELETE /api/signals/{id}` sets `deleted_at`; a separate explicit "purge" action removes the row and file permanently.
3. **Database data lives outside the repo and outside containers' writable layer** (named Docker volume, or the native PostgreSQL data directory).
4. **Uploaded IQ files live in `DATA_DIR`**, never in a temp directory. The database stores the path and a SHA-256 hash.
5. **Schema changes only through Alembic migrations.** Never drop and recreate tables to change the schema.
6. **Backups are scripted and tested** (Section 9). A backup that has never been restored is not a backup.
7. **Analyses are immutable.** Re-analysing creates a new row; old results stay for history and comparison.
8. **Store model provenance** with each analysis (model name, version, trained date), so old results remain interpretable after retraining.

---

## 3. Choose one setup path

### Path A — Docker (recommended if Docker Desktop is installed)

Create `docker-compose.yml` in the repo root:

```yaml
services:
  db:
    image: postgres:16
    container_name: rfsi-db
    restart: unless-stopped
    environment:
      POSTGRES_USER: rfsi
      POSTGRES_PASSWORD: ${DB_PASSWORD}
      POSTGRES_DB: rfsi
    ports:
      - "127.0.0.1:5432:5432"      # bind to localhost only
    volumes:
      - rfsi_pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U rfsi -d rfsi"]
      interval: 5s
      timeout: 5s
      retries: 10

volumes:
  rfsi_pgdata:
```

Run:

```bash
cp .env.example .env          # then set DB_PASSWORD
docker compose up -d db
docker compose ps             # db should be "healthy"
```

Important: `docker compose down` keeps your data. **`docker compose down -v` deletes the volume and all data.** Put that warning in the README and the Makefile.

### Path B — Native PostgreSQL install (no Docker)

1. Install PostgreSQL 16 (or newer) from https://www.postgresql.org/download/ (Windows installer, macOS Homebrew `brew install postgresql@16`, Linux `apt install postgresql`).
2. Make sure the service starts automatically at boot.
3. Create the role and database (replace the password):

```bash
psql -U postgres
```
```sql
CREATE ROLE rfsi WITH LOGIN PASSWORD 'change-me';
CREATE DATABASE rfsi OWNER rfsi ENCODING 'UTF8';
CREATE DATABASE rfsi_test OWNER rfsi ENCODING 'UTF8';
\q
```

### Path C — Free hosted PostgreSQL (optional, for access from anywhere)

Hosted providers (for example Neon or Supabase) offer free PostgreSQL tiers. Free-tier limits, pausing behaviour, and retention policies change, so **check the provider's current terms before relying on one for long-term storage**, and still keep your own scheduled `pg_dump` backups. The app only needs a `DATABASE_URL`, so switching later is a config change.

---

## 4. Configuration

`.env.example` (commit this) and `.env` (git-ignored):

```env
# Database
DB_PASSWORD=change-me
DATABASE_URL=postgresql+psycopg://rfsi:change-me@localhost:5432/rfsi
TEST_DATABASE_URL=postgresql+psycopg://rfsi:change-me@localhost:5432/rfsi_test

# Persistent file storage (absolute path, outside the repo)
DATA_DIR=/home/you/rfsi-data          # Windows example: C:/rfsi-data
BACKUP_DIR=/home/you/rfsi-backups     # ideally on a different drive

# Limits
MAX_UPLOAD_MB=100
```

Backend dependencies:

```bash
pip install "psycopg[binary]" alembic sqlalchemy pydantic-settings
pip freeze > requirements.txt
```

`core/config.py` reads these with `pydantic-settings`. The app must **fail at startup with a clear message** if `DATABASE_URL` is missing or the database is unreachable. It must never silently fall back to SQLite.

`DATA_DIR` layout (created on startup if missing):

```
DATA_DIR/
├── uploads/         # <sha256>.<ext>  (content-addressed, deduplicated)
├── exports/         # generated CSV/JSON/Markdown reports (optional cache)
└── models/          # optional copy of trained model files
```

---

## 5. Database engine and session (`backend/app/database/`)

```python
# database/session.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from app.core.config import settings

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,        # recover from dropped connections
    pool_size=5,
    max_overflow=10,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

Routers receive the session with `Depends(get_db)`. Commit explicitly in the service layer; roll back on exceptions.

---

## 6. Schema

Use SQLAlchemy 2.0 ORM models in `models/orm.py`. The equivalent SQL is below as the reference the agent must match. Use `TIMESTAMPTZ` (UTC) everywhere and `JSONB` for structured results.

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;   -- for gen_random_uuid()

CREATE TABLE signals (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            TEXT        NOT NULL,
    source          TEXT        NOT NULL CHECK (source IN ('upload','sample','generated')),
    file_format     TEXT,
    file_path       TEXT        NOT NULL,          -- relative to DATA_DIR
    file_sha256     CHAR(64)    NOT NULL,
    file_size_bytes BIGINT      NOT NULL,
    num_samples     BIGINT      NOT NULL CHECK (num_samples >= 1024),
    sample_rate_hz  DOUBLE PRECISION NOT NULL CHECK (sample_rate_hz > 0),
    center_freq_hz  DOUBLE PRECISION,
    true_label      TEXT,                          -- only for samples/generated
    generator_params JSONB,                        -- seed, sps, etc.
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at      TIMESTAMPTZ                    -- soft delete
);
CREATE INDEX ix_signals_created_at ON signals (created_at DESC);
CREATE INDEX ix_signals_sha256     ON signals (file_sha256);
CREATE INDEX ix_signals_active     ON signals (created_at DESC) WHERE deleted_at IS NULL;

CREATE TABLE model_runs (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_name       TEXT        NOT NULL,         -- random_forest | svm | isolation_forest
    version          TEXT        NOT NULL,
    trained_at       TIMESTAMPTZ NOT NULL,
    sklearn_version  TEXT        NOT NULL,
    feature_names    JSONB       NOT NULL,
    class_labels     JSONB,
    metrics          JSONB       NOT NULL,         -- accuracy, confusion matrix, per-SNR curve ...
    artifact_path    TEXT        NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (model_name, version)
);

CREATE TABLE analyses (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    signal_id        UUID        NOT NULL REFERENCES signals(id) ON DELETE RESTRICT,
    classifier_run_id UUID       REFERENCES model_runs(id),
    anomaly_run_id   UUID        REFERENCES model_runs(id),
    metrics          JSONB       NOT NULL,         -- SignalMetrics
    classification   JSONB       NOT NULL,         -- ClassificationResult
    anomaly          JSONB       NOT NULL,         -- AnomalyResult
    summary_text     TEXT        NOT NULL,
    findings         JSONB       NOT NULL,
    predicted_label  TEXT        NOT NULL,         -- denormalised for fast filtering
    confidence       DOUBLE PRECISION NOT NULL,
    snr_db           DOUBLE PRECISION,
    bandwidth_99_hz  DOUBLE PRECISION,
    is_anomaly       BOOLEAN     NOT NULL,
    anomaly_score    DOUBLE PRECISION NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at       TIMESTAMPTZ
);
CREATE INDEX ix_analyses_signal      ON analyses (signal_id, created_at DESC);
CREATE INDEX ix_analyses_created_at  ON analyses (created_at DESC);
CREATE INDEX ix_analyses_label       ON analyses (predicted_label);
CREATE INDEX ix_analyses_anomaly     ON analyses (is_anomaly) WHERE is_anomaly;
```

Notes:
- `ON DELETE RESTRICT` on `analyses.signal_id`: a signal with analyses cannot be hard-deleted by accident. Soft delete hides both; **purge** deletes analyses first, inside one transaction, then the signal, then the file.
- The denormalised columns (`predicted_label`, `confidence`, `snr_db`, …) are written from the same objects that go into the JSONB columns, in the same transaction, so they cannot drift apart. Add a test for this.
- Plot arrays (spectrum, spectrogram) are **not stored** in the database; they are recomputed from the stored IQ file on demand (or cached in `DATA_DIR/exports/`). This keeps the database small.
- Optional later: `app_settings` table for user preferences.

### Behaviour the API must follow
- All list/history queries filter `deleted_at IS NULL` by default; `?include_deleted=true` is optional.
- Uploads are **deduplicated by SHA-256**: if the same file is uploaded again, reuse the stored file but create a new `signals` row only if the metadata (sample rate, name) differs; otherwise return the existing signal.
- File write and DB insert are one logical unit: write the file to a temp name, insert the row, then atomically rename; on failure, remove the temp file.

---

## 7. Migrations with Alembic

```bash
cd backend
alembic init alembic
```

Edit `alembic/env.py`:
- Import `Base` from `app.database.session` and all ORM models (`import app.models.orm`).
- Set `target_metadata = Base.metadata`.
- Read the URL from `settings.database_url` (do not hard-code credentials in `alembic.ini`).

Create and apply the first migration:

```bash
alembic revision --autogenerate -m "initial schema"
# REVIEW the generated file: add the pgcrypto extension, partial indexes and CHECK constraints by hand if autogenerate missed them
alembic upgrade head
```

Rules:
- Every schema change = a new migration file, committed to Git.
- Never edit a migration that has already been applied; add a new one.
- `make db-upgrade` runs `alembic upgrade head`. The app may check on startup that the database is at `head` and print a clear instruction if not, but **must not auto-drop or auto-reset anything**.

Makefile targets to add:

```makefile
db-up:        ; docker compose up -d db
db-upgrade:   ; cd backend && alembic upgrade head
db-revision:  ; cd backend && alembic revision --autogenerate -m "$(m)"
db-backup:    ; ./scripts/backup.sh
db-restore:   ; ./scripts/restore.sh $(file)
```

---

## 8. Testing the database layer

- Tests use `TEST_DATABASE_URL` (the separate `rfsi_test` database). **Never run tests against the real database.** Add a guard: refuse to run if the test URL equals `DATABASE_URL`.
- `conftest.py`: run `alembic upgrade head` once per test session; wrap each test in a transaction that rolls back, or truncate tables between tests.
- Required tests:
  - Migration applies cleanly on an empty database and `alembic downgrade base` then `upgrade head` also works.
  - Data written in one session is readable after the engine is disposed and recreated (persistence).
  - Soft delete hides rows from history; purge removes row and file.
  - Duplicate upload returns the same stored file (hash dedupe).
  - Denormalised columns equal the JSONB values.
  - History filters (label, anomaly, date range) and pagination return correct rows.
  - CSV/JSON export matches the database content.
  - App refuses to start with an unreachable database and prints a readable error.

---

## 9. Backups and restore

Long-term storage needs backups of **both** the database and `DATA_DIR/uploads`.

`scripts/backup.sh` (and a Windows `backup.ps1` equivalent):

```bash
#!/usr/bin/env bash
set -euo pipefail
source .env
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p "$BACKUP_DIR"

# Database (custom format, compressed)
# Docker:
docker exec rfsi-db pg_dump -U rfsi -Fc rfsi > "$BACKUP_DIR/rfsi-db-$STAMP.dump"
# Native alternative:
# PGPASSWORD="$DB_PASSWORD" pg_dump -h localhost -U rfsi -Fc rfsi > "$BACKUP_DIR/rfsi-db-$STAMP.dump"

# Uploaded signal files
tar -czf "$BACKUP_DIR/rfsi-files-$STAMP.tar.gz" -C "$DATA_DIR" uploads

# Keep the 30 most recent backups of each kind (never touches the live data)
ls -1t "$BACKUP_DIR"/rfsi-db-*.dump        | tail -n +31 | xargs -r rm --
ls -1t "$BACKUP_DIR"/rfsi-files-*.tar.gz   | tail -n +31 | xargs -r rm --
echo "Backup complete: $STAMP"
```

`scripts/restore.sh <dump-file>` — restores into a **new, empty database** (never over live data without an explicit confirmation prompt):

```bash
createdb -U rfsi rfsi_restore_check
pg_restore -U rfsi -d rfsi_restore_check --no-owner "$1"
```

Schedule it:
- Linux/macOS: `cron` (for example daily at 02:00).
- Windows: Task Scheduler running `backup.ps1`.
- Keep at least one copy on a **different drive or cloud storage**.

Restore drill (do once, record the date in `PROGRESS.md`): restore the latest dump into `rfsi_restore_check`, point a throwaway backend at it, and confirm the history page shows the old analyses.

---

## 10. Migrating existing SQLite data (only if the agent already created any)

If no SQLite data exists yet (the project had no code when this file was written), skip this section. Otherwise:

1. Back up `backend/storage/app.db` and `backend/storage/uploads/`.
2. Write `scripts/migrate_sqlite_to_postgres.py`: read rows with SQLAlchemy from the SQLite file, copy uploaded files into `DATA_DIR/uploads/<sha256>.<ext>`, insert rows into PostgreSQL preserving IDs and timestamps (convert to UTC), and print row counts per table.
3. Verify counts match and spot-check five analyses in the UI.
4. Keep the SQLite file archived; do not delete it until a Postgres backup has been restored successfully once.

---

## 11. Operations and troubleshooting

| Symptom | Check |
|---|---|
| `connection refused` | Container/service running? `docker compose ps` or the PostgreSQL service status; port 5432 free? |
| `password authentication failed` | `DATABASE_URL` password matches `DB_PASSWORD` / the role password. If you changed `DB_PASSWORD` after the first run, the existing volume keeps the old one — change it with `ALTER ROLE rfsi PASSWORD '...'`. |
| `relation "signals" does not exist` | Run `make db-upgrade`. |
| Data gone after restart | You probably ran `docker compose down -v` or used a container without a volume. Restore from backup. |
| Disk filling up | Check `DATA_DIR/uploads` size; the database itself stays small because plots are not stored. Consider purging soft-deleted signals the user no longer needs. |

Health endpoint: `GET /api/health` must report `{"database": "ok"}` after running a trivial query (`SELECT 1`), plus the current Alembic revision.

Security basics:
- Bind PostgreSQL to `127.0.0.1` only (as in the compose file).
- Use a non-default password; never commit `.env`.
- The app's DB role needs no superuser rights.
- All SQL goes through SQLAlchemy with bound parameters. No string-built SQL.

---

## 12. Agent tasks (add to `PROGRESS.md` and do in Phase 0 and 2)

Update `AGENT.md`:
- Section 0 and Section 3 tech tables: replace SQLite with PostgreSQL + Alembic + psycopg.
- Section 6.5: replace with the schema in this file.
- Phase 2: replace "SQLite tables" with "PostgreSQL schema via Alembic migration".
- Section 2 repo layout: add `docker-compose.yml`, `.env.example`, `backend/alembic/`, `scripts/`.
- Section 12 checklist: add "Data persists across restarts, and a backup restore has been tested".

Checklist for `PROGRESS.md`:

- ☐ Choose setup path (A Docker / B native / C hosted) and record it
- ☐ PostgreSQL running; `rfsi` and `rfsi_test` databases created
- ☐ `.env.example`, `.env`, `DATA_DIR` and `BACKUP_DIR` configured
- ☐ `psycopg`, `alembic` installed; `requirements.txt` updated
- ☐ `database/session.py` and `core/config.py` implemented; startup fails clearly without a database
- ☐ ORM models match the schema in Section 6
- ☐ First Alembic migration reviewed and applied
- ☐ Upload flow: temp write → insert → rename; SHA-256 dedupe
- ☐ Soft delete and purge implemented
- ☐ Database tests (Section 8) passing, using the separate test database
- ☐ `/api/health` reports database status and migration revision
- ☐ Backup and restore scripts written
- ☐ Restore drill completed and date recorded
- ☐ Scheduled backup configured
- ☐ README section "Where is my data stored" written

**Acceptance:** analyse a signal, stop all servers, restart the machine (or at least the database service), start the app, and the signal, its analysis, and its report are all still there. Then run the backup and restore drill successfully.