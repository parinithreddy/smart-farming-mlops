"""Quality gate: a retrained model that is clearly worse than the current one fails the build.

Limits sit a little below the current scores (F1 0.928, recall 0.904, precision 0.953).
All scores are on the generated dataset, not on field data.
"""
import ml_runtime


def test_classifier_is_good_enough():
    clf = ml_runtime.metrics()["classifier"]
    best = next(m for m in clf["models"] if m["name"] == clf["best"])
    assert best["f1"] >= 0.90
    assert best["recall"] >= 0.87
    assert best["precision"] >= 0.90


def test_forecast_beats_assuming_no_change():
    for h in ml_runtime.metrics()["forecast"]["horizons"]:
        assert h["mae"] < h["baseline_mae"], h


def test_fault_detector_catches_injected_faults():
    an = ml_runtime.metrics()["anomaly"]
    assert an["recall"] >= 0.9 and an["precision"] >= 0.9


def test_saved_model_gives_sensible_answers():
    dry, _ = ml_runtime.dry_probability(22, 34, 35, 14, 35)
    wet, _ = ml_runtime.dry_probability(70, 24, 80, 14, 35)
    assert dry > 0.9 and wet < 0.1
