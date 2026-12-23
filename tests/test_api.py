from fastapi.testclient import TestClient

from app.backend.main import app


def test_health():
    r = TestClient(app).get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_page_is_revalidated():
    """Browsers must ask for the page again after an update, not show a stored old copy."""
    r = TestClient(app).get("/")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
