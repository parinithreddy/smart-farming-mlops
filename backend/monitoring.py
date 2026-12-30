"""Structured logs and health figures for the running API.

Every request and every prediction becomes one JSON line in backend/data/api.log (and on the console).
GET /api/monitoring summarises them and compares recent readings with the training data.
"""
import json
import logging
import os
import statistics
import time
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path

import ml_runtime

LOG_FILE = Path(os.getenv("LOG_FILE", Path(__file__).parent / "data" / "api.log"))
DRIFT_ALERT_SHARE = 0.10  # training data itself has about 2% outside its 1-99% range
DRIFT_MIN_READINGS = 50

log = logging.getLogger("smartfarm")
# shortcut: figures cover this process since it started, move to Prometheus when running several workers
_recent = deque(maxlen=1000)  # (status code, milliseconds)
_started = time.time()


def setup_logging() -> None:
    if any(isinstance(h, RotatingFileHandler) for h in log.handlers):
        return
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    for handler in (logging.StreamHandler(), RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=3)):
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def log_event(event: str, level: int = logging.INFO, **fields) -> None:
    log.log(level, json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **fields}))


async def log_requests(request, call_next):
    """Middleware: log method, path, status and latency of every API request."""
    if not request.url.path.startswith("/api"):
        return await call_next(request)
    t0 = time.perf_counter()
    status, error = 500, None
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception as e:
        error = repr(e)
        raise
    finally:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        _recent.append((status, ms))
        log_event("request", logging.ERROR if status >= 500 else logging.INFO,
                  method=request.method, path=request.url.path, status=status, ms=ms,
                  **({"error": error} if error else {}))


def model_info() -> dict | None:
    m = ml_runtime.metrics()
    if not m:
        return None
    return {"name": m["classifier"]["best"], "trained_at": m["trained_at"], **m.get("version", {})}


def drift(rows: list[dict]) -> dict:
    """Share of recent readings outside the range that held 98% of the training readings."""
    ranges = (ml_runtime.metrics() or {}).get("training_range")
    if not ranges or len(rows) < DRIFT_MIN_READINGS:
        return {"status": "not enough data", "readings": len(rows)}
    outside = {f: round(sum(not lo <= r[f] <= hi for r in rows) / len(rows), 3) for f, (lo, hi) in ranges.items()}
    alert = max(outside.values()) > DRIFT_ALERT_SHARE
    return {"status": "drift" if alert else "ok", "readings": len(rows), "share_outside_training_range": outside}


def request_stats() -> dict:
    ms = sorted(m for _, m in _recent)
    return {
        "uptime_seconds": round(time.time() - _started),
        "requests": len(ms),
        "server_errors": sum(s >= 500 for s, _ in _recent),
        "median_ms": round(statistics.median(ms), 1) if ms else None,
        "p95_ms": ms[int(0.95 * (len(ms) - 1))] if ms else None,
    }
