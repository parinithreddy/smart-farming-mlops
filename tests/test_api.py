"""The API and the pump safety rules, using the trained models."""
import pytest


def test_health(client):
    assert client.get("/api/health").json()["ok"] is True


def test_no_readings_yet(client):
    assert client.get("/api/recommendation").status_code == 404
    assert client.get("/api/readings/latest").json()["reading"] is None


@pytest.mark.parametrize("bad", [{"soil_moisture": 140}, {"temperature": 200}, {"humidity": -5}, {"humidity": "wet"}])
def test_impossible_readings_are_rejected(client, bad):
    body = {"soil_moisture": 50, "temperature": 30, "humidity": 50, **bad}
    assert client.post("/api/readings", json=body).status_code == 422
    assert client.get("/api/readings/latest").json()["reading"] is None


def test_dry_soil_starts_pump_and_uses_the_ml_model(send):
    out = send(25)
    assert out["pump"] == "on" and out["trigger"] == "ai"
    assert out["recommendation"]["source"] != "rules"
    assert out["recommendation"]["reason"]
    assert 2 <= out["recommendation"]["duration_minutes"] <= 15


def test_wet_soil_keeps_pump_off(send):
    assert send(58)["pump"] == "off"


def test_pump_stops_when_target_is_reached(send):
    assert send(30)["pump"] == "on"
    assert send(61)["pump"] == "off"


def test_sudden_zero_does_not_start_pump(client, send):
    for soil in (50, 50, 49.9, 49.8, 49.8):
        send(soil)
    out = send(0)
    assert out["pump"] == "off"
    assert "faulty" in out["recommendation"]["reason"]
    found = client.get("/api/anomalies").json()["anomalies"]
    assert [a["soil_moisture"] for a in found] == [0]


def test_manual_mode_ignores_the_ai(client, send):
    client.put("/api/settings", json={"mode": "manual"})
    assert send(20)["pump"] == "off"
    assert client.post("/api/pump", json={"action": "on", "duration_minutes": 5}).json()["trigger"] == "manual"
    assert client.post("/api/pump", json={"action": "off"}).json()["pump"] == "off"


def test_forecast_covers_six_hours(client, send):
    send(45)
    points = client.get("/api/forecast").json()["points"]
    assert [p["hours"] for p in points] == [1, 2, 3, 4, 5, 6]
    assert all(0 <= p["soil_moisture"] <= 100 for p in points)
