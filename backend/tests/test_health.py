from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_ok() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database"] == "ok"
    assert data["alembic_revision"] == "0002_add_user_id"
    assert "version" in data
    assert "models_loaded" in data
    assert set(data["models_loaded"].keys()) == {"random_forest", "svm", "anomaly"}
