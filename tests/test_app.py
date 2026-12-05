import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not (ROOT / "artifacts/report.json").exists(), reason="Train demo artifacts first"
)
def test_demo_renders_and_threshold_changes():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) >= 4
    app.slider[0].set_value(1.0).run()
    assert not app.exception
    assert app.metric[1].value == "0.0%"
    app.selectbox[0].select("Logistic regression").run()
    assert not app.exception


@pytest.mark.skipif(
    not (ROOT / "artifacts/report.json").exists(), reason="Train demo artifacts first"
)
def test_artifacts_have_disjoint_splits_and_validation_selected_winner():
    splits = pd.read_csv(ROOT / "artifacts/split_ids.csv")
    assert not splits.EventId.duplicated().any()
    assert set(splits.split) == {"train", "validation", "test"}
    report = json.loads((ROOT / "artifacts/report.json").read_text())
    winner = max(report["models"], key=lambda n: report["models"][n]["validation"]["ams"])
    assert winner == report["selected_model"]
    scores = pd.read_csv(ROOT / "artifacts/test_predictions.csv")
    for model in report["models"].values():
        assert np.isfinite(scores[model["slug"]]).all()
        assert scores[model["slug"]].between(0, 1).all()
