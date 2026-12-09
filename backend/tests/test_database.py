import csv
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from alembic import command
from app.core.config import settings
from app.database import session as db_session
from app.main import app
from app.models.orm import AnalysisRecord

client = TestClient(app)


def test_alembic_downgrade_and_upgrade() -> None:
    test_url = os.environ["ALEMBIC_DATABASE_URL"]
    alembic_cfg = Config(str(settings.base_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(settings.base_dir / "alembic"))
    # Ensure clean downgrade to base and upgrade back to head
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")
    rev = db_session.verify_database_connection()
    assert rev == "0002_add_user_id"
    assert test_url


def test_persistence_across_engine_dispose() -> None:
    gen = client.post(
        "/api/signals/generate",
        json={"modulation": "AM", "snr_db": 15.0, "num_samples": 4096, "seed": 71},
    )
    assert gen.status_code == 200
    sid = gen.json()["id"]

    assert db_session.engine is not None
    db_session.engine.dispose()

    fetched = client.get(f"/api/signals/{sid}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == sid
    client.post(f"/api/signals/{sid}/purge")


def test_soft_delete_and_purge_lifecycle() -> None:
    gen = client.post(
        "/api/signals/generate",
        json={"modulation": "FM", "snr_db": 14.0, "num_samples": 4096, "seed": 72},
    )
    assert gen.status_code == 200
    sig = gen.json()
    sid = sig["id"]
    sha = sig["file_sha256"]
    file_path = Path(settings.uploads_dir) / f"{sha}.npy"
    assert file_path.exists()

    an = client.post(f"/api/signals/{sid}/analyze")
    assert an.status_code == 200
    aid = an.json()["id"]

    # Soft delete hides signal and analysis from default queries
    del_resp = client.delete(f"/api/signals/{sid}")
    assert del_resp.status_code == 200
    assert del_resp.json()["soft_deleted"] is True

    assert client.get(f"/api/signals/{sid}").status_code == 404
    assert client.get(f"/api/signals/{sid}?include_deleted=true").status_code == 200

    hist_active = client.get("/api/history?limit=100").json()["items"]
    assert all(item["analysis_id"] != aid for item in hist_active)

    hist_all = client.get("/api/history?limit=100&include_deleted=true").json()["items"]
    assert any(item["analysis_id"] == aid for item in hist_all)

    # Purge removes rows and unreferenced file permanently
    purge_resp = client.post(f"/api/signals/{sid}/purge")
    assert purge_resp.status_code == 200
    assert purge_resp.json()["purged"] is True
    assert client.get(f"/api/signals/{sid}?include_deleted=true").status_code == 404
    assert not file_path.exists()


def test_duplicate_upload_sha256_dedupe() -> None:
    t = np.arange(2048, dtype=np.float32) / 1_000_000.0
    iq = np.exp(1j * 2.0 * np.pi * 50_000.0 * t).astype(np.complex64)
    buf1 = io.BytesIO()
    np.save(buf1, iq, allow_pickle=False)
    raw = buf1.getvalue()

    r1 = client.post(
        "/api/signals/upload",
        files={"file": ("dup_sig.npy", io.BytesIO(raw), "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    r2 = client.post(
        "/api/signals/upload",
        files={"file": ("dup_sig.npy", io.BytesIO(raw), "application/octet-stream")},
        data={"sample_rate_hz": "1000000"},
    )
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["id"] == r2.json()["id"]
    assert r1.json()["file_sha256"] == r2.json()["file_sha256"]
    client.post(f"/api/signals/{r1.json()['id']}/purge")


def test_denormalized_columns_equal_jsonb_and_exports_match_db() -> None:
    gen = client.post(
        "/api/signals/generate",
        json={"modulation": "QPSK", "snr_db": 15.0, "num_samples": 4096, "seed": 73},
    )
    sid = gen.json()["id"]
    try:
        an = client.post(f"/api/signals/{sid}/analyze")
        assert an.status_code == 200
        aid = an.json()["id"]

        assert db_session.SessionLocal is not None
        with db_session.SessionLocal() as db:
            row = db.scalars(select(AnalysisRecord).where(AnalysisRecord.id == aid)).one()
            assert row.predicted_label == row.classification["predicted"]
            assert row.confidence == pytest.approx(row.classification["confidence"])
            assert row.snr_db == row.metrics["snr_db"]
            assert row.bandwidth_99_hz == pytest.approx(row.metrics["bandwidth_99_hz"])
            assert row.is_anomaly == row.anomaly["is_anomaly"]
            assert row.anomaly_score == pytest.approx(row.anomaly["score"])

        # CSV export matches DB row
        csv_resp = client.get("/api/history/export?format=csv")
        rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        matching = [r for r in rows if r["analysis_id"] == aid]
        assert len(matching) == 1
        assert matching[0]["predicted"] == row.predicted_label

        # JSON export matches DB row
        json_resp = client.get("/api/history/export?format=json")
        parsed = json.loads(json_resp.text)
        assert any(item["id"] == aid for item in parsed)
    finally:
        client.post(f"/api/signals/{sid}/purge")


def test_user_isolation_via_x_user_id() -> None:
    g = client.post(
        "/api/signals/generate",
        json={"modulation": "BPSK", "snr_db": 12.0, "num_samples": 4096, "seed": 88},
        headers={"X-User-Id": "user-a"},
    )
    assert g.status_code == 200
    sid = g.json()["id"]
    try:
        stats_a = client.get("/api/stats", headers={"X-User-Id": "user-a"}).json()
        assert stats_a["total_signals"] >= 1

        stats_b = client.get("/api/stats", headers={"X-User-Id": "user-b"}).json()
        assert stats_b["total_signals"] == 0
        assert stats_b["total_analyses"] == 0

        # user-b cannot access user-a's signal
        assert client.get(f"/api/signals/{sid}", headers={"X-User-Id": "user-b"}).status_code == 404
    finally:
        client.post(f"/api/signals/{sid}/purge", headers={"X-User-Id": "user-a"})


def test_unreachable_database_fails_clearly() -> None:
    bad_engine = db_session.create_db_engine(
        "postgresql+psycopg://rfsi:wrong@127.0.0.1:59999/nonexistent"
    )
    try:
        with pytest.raises(RuntimeError, match="Unable to connect to PostgreSQL"):
            db_session.verify_database_connection(bad_engine)
    finally:
        bad_engine.dispose()
