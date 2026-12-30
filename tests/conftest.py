import logging
from logging.handlers import RotatingFileHandler

import pytest
from fastapi.testclient import TestClient

import database
import main
import monitoring


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real API on an empty temporary database."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(monitoring, "LOG_FILE", tmp_path / "api.log")
    monitoring._recent.clear()
    with TestClient(main.app) as c:
        yield c
    for h in monitoring.log.handlers[:]:  # so the next test logs to its own file
        if type(h) in (logging.StreamHandler, RotatingFileHandler):
            monitoring.log.removeHandler(h)
            h.close()


@pytest.fixture
def send(client):
    def _send(soil, temperature=30, humidity=50):
        r = client.post("/api/readings", json={"soil_moisture": soil, "temperature": temperature, "humidity": humidity})
        assert r.status_code == 200, r.text
        return r.json()
    return _send
