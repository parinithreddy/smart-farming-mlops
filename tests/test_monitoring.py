"""Logs, model version and drift."""
import json

import ml_runtime
import monitoring


def test_requests_and_predictions_are_logged(client, send):
    send(25)
    events = [json.loads(line) for line in monitoring.LOG_FILE.read_text().splitlines()]
    assert events[0]["event"] == "startup" and events[0]["model"]["name"]
    prediction = next(e for e in events if e["event"] == "prediction")
    assert prediction["soil_moisture"] == 25 and prediction["irrigate"] is True and prediction["pump"] == "on"
    request = next(e for e in events if e["event"] == "request")
    assert (request["path"], request["status"]) == ("/api/readings", 200) and request["ms"] > 0


def test_monitoring_summary(client, send):
    send(50)
    m = client.get("/api/monitoring").json()
    assert m["device"]["online"] is True
    assert m["api"]["requests"] == 1 and m["api"]["server_errors"] == 0 and m["api"]["p95_ms"] > 0
    assert m["model"]["git_commit"] and m["model"]["registry_version"]
    assert m["drift"]["status"] == "not enough data"


def test_drift_is_flagged_only_for_unusual_readings():
    middle = {f: (lo + hi) / 2 for f, (lo, hi) in ml_runtime.metrics()["training_range"].items()}
    assert monitoring.drift([middle] * 60)["status"] == "ok"
    hot = {**middle, "temperature": 60}
    result = monitoring.drift([middle] * 40 + [hot] * 20)
    assert result["status"] == "drift"
    assert result["share_outside_training_range"]["temperature"] > 0.3
