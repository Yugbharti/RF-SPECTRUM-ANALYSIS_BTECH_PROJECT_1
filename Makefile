.PHONY: backend frontend train test samples lint db-up db-upgrade db-revision db-backup db-restore

backend:
	cd backend && .venv/Scripts/uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

train:
	cd backend && .venv/Scripts/python -m app.ml.train

test:
	cd backend && .venv/Scripts/pytest -q

samples:
	cd backend && .venv/Scripts/python -m app.dsp.make_samples

lint:
	cd backend && .venv/Scripts/ruff check app tests
	cd frontend && npm run lint

# WARNING: docker compose down -v deletes the Postgres volume and all data!
db-up:
	docker compose up -d db

db-upgrade:
	cd backend && .venv/Scripts/alembic upgrade head

db-revision:
	cd backend && .venv/Scripts/alembic revision --autogenerate -m "$(m)"

db-backup:
	powershell -ExecutionPolicy Bypass -File scripts/backup.ps1

db-restore:
	powershell -ExecutionPolicy Bypass -File scripts/restore.ps1 -DumpFile "$(file)"
