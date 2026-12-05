import numpy as np
import pandas as pd
import pytest

from higgslab.data import FEATURES, feature_frame
from higgslab.metrics import ams, evaluate, threshold_curve


def test_ams_matches_hand_calculation():
    expected = np.sqrt(2 * ((5 + 20 + 10) * np.log(1 + 5 / 30) - 5))
    assert ams(5, 20) == pytest.approx(expected)
    assert ams(0, 0) == 0
    with pytest.raises(ValueError):
        ams(-1, 0)


def test_threshold_uses_weighted_yields_not_counts():
    metrics = evaluate([1, 1, 0, 0], [0.9, 0.3, 0.8, 0.1], [2, 3, 10, 20], 0.5)
    assert metrics["signal_yield"] == 2
    assert metrics["background_yield"] == 10
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["recall"] == 0.5
    assert all(p["ams"] >= 0 for p in threshold_curve([1, 0], [0.9, 0.1], [1, 2]))


def test_schema_removes_leakage_columns_and_missing_sentinel():
    data = pd.DataFrame([{**dict.fromkeys(FEATURES, 1.0), "Weight": 999, "Label": "s"}])
    data.loc[0, FEATURES[0]] = -999
    result = feature_frame(data)
    assert list(result) == FEATURES
    assert pd.isna(result.iloc[0, 0])
    with pytest.raises(ValueError, match="Missing required"):
        feature_frame(data.drop(columns=FEATURES[1]))
    data.loc[0, FEATURES[0]] = float("inf")
    with pytest.raises(ValueError, match="infinity"):
        feature_frame(data)


def test_no_events_selected_is_valid():
    result = evaluate([0, 1], [0.1, 0.2], [10, 2], 1.0)
    assert result["ams"] == 0
    assert result["precision"] == 0
    assert result["recall"] == 0
