import pytest
from fastapi.testclient import TestClient

import database
import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real API on an empty temporary database."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def send(client):
    def _send(soil, temperature=30, humidity=50):
        r = client.post("/api/readings", json={"soil_moisture": soil, "temperature": temperature, "humidity": humidity})
        assert r.status_code == 200, r.text
        return r.json()
    return _send
