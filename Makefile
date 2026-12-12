.PHONY: backend frontend train test samples lint db-up db-upgrade db-revision db-backup db-restore bench report-artifacts dataset-fetch dataset-convert features train-radioml eval-radioml generator-diagnose generator-calibrate generator-eval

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

bench:
	backend/.venv/Scripts/python scripts/bench_report.py

report-artifacts: bench
	backend/.venv/Scripts/python scripts/report_artifacts.py

dataset-fetch:
	@echo "Download RML2016.10a.tar.bz2 from https://www.deepsig.ai/datasets/ (CC BY-NC-SA 4.0) and place in backend/datasets/raw/"

dataset-convert:
	backend/.venv/Scripts/python scripts/convert_radioml.py

features:
	backend/.venv/Scripts/python scripts/extract_radioml_features.py

train-radioml:
	backend/.venv/Scripts/python -u scripts/train_radioml.py

eval-radioml: train-radioml report-artifacts

generator-diagnose:
	backend/.venv/Scripts/python scripts/diagnose_generator.py

generator-calibrate:
	backend/.venv/Scripts/python -u scripts/calibrate_radioml_generator.py

generator-eval:
	backend/.venv/Scripts/python -u scripts/eval_radioml_generator.py
