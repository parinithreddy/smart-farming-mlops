"""Feature engineering and labels."""
import numpy as np
import pandas as pd
import pytest

from ml_features import CLASSIFIER_FEATURES, feature_row, hour_cyclic, vpd_kpa
from train import THRESHOLDS, add_features, build_classification_set, next_water_index


def test_vpd_known_values():
    assert vpd_kpa(25, 50) == pytest.approx(1.584, abs=0.01)  # FAO-56: es(25 C) = 3.168 kPa
    assert vpd_kpa(30, 100) == 0


def test_midnight_is_close_to_23h():
    assert np.linalg.norm(np.subtract(hour_cyclic(23.9), hour_cyclic(0))) < 0.05


def test_training_and_live_features_match():
    df = add_features(pd.DataFrame({"soil_moisture": [41.0], "temperature": [31.0], "humidity": [45.0], "hour": [14.5]}))
    df["moisture_min"] = 35
    live = feature_row(41.0, 31.0, 45.0, 14.5, 35)
    for name in CLASSIFIER_FEATURES:
        assert df[name].iloc[0] == pytest.approx(live[name]), name


def test_next_water_index():
    assert next_water_index(np.array([0, 1, 0, 0, 1])).tolist() == [1, 4, 4, 4, 5]


def test_labels_look_three_hours_ahead_but_not_past_watering():
    n = 80  # 5-minute steps; 3 hours = 36 steps
    soil = np.full(n, 50.0)
    soil[40:] = 20.0
    df = pd.DataFrame({"soil_moisture": soil, "is_anomaly": 0, "irrigation_event": 0, "rain_event": 0})

    def labels(frame):
        d = build_classification_set(frame)
        return d[d.moisture_min == THRESHOLDS[0]].label.to_numpy()

    assert labels(df)[3] == 0 and labels(df)[4] == 1  # row 4 + 36 steps reaches the dry reading
    df.loc[20, "irrigation_event"] = 1
    assert labels(df)[10] == 0  # watering at row 20 ends the window
