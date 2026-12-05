"""Interactive demo: streamlit run app.py."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from higgslab.data import feature_frame
from higgslab.metrics import evaluate

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
st.set_page_config(page_title="Higgs Signal Lab", page_icon="⚛", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1300px;padding-top:2.5rem}
h1{font-size:3.4rem!important;letter-spacing:-.06em;line-height:1.05!important}
[data-testid="stMetric"]{background:#10232f;border:1px solid #244150;border-radius:12px;padding:18px}
.kicker{color:#78efcf;font-family:monospace;letter-spacing:.2em;font-size:12px}
.sub{color:#a9c0cd;font-size:18px;max-width:780px}
</style>""",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="kicker">ALEXRIDERSPY / PARTICLE PHYSICS × MACHINE LEARNING</div>',
    unsafe_allow_html=True,
)
st.title("Find the signal.\nUnderstand the noise.")
st.markdown(
    '<p class="sub">Explore simulated particle collisions. Compare three models. See what happens when you change the decision.</p>',
    unsafe_allow_html=True,
)
st.caption(
    "ATLAS Higgs → ττ challenge · Simulated events, not a new particle discovery · Built by Sreemanti Dey"
)


@st.cache_data
def load_artifacts():
    return json.loads((ARTIFACTS / "report.json").read_text()), pd.read_csv(
        ARTIFACTS / "test_predictions.csv"
    )


@st.cache_resource
def load_model(slug):
    # Only load locally trained repository artifacts. Never deserialize uploaded models.
    return joblib.load(ARTIFACTS / f"{slug}.joblib")


if not (ARTIFACTS / "report.json").exists():
    st.info("Train the models first. Run the command below, then refresh this page.")
    st.code("python -m higgslab.train --rows 60000", language="bash")
    st.stop()

report, predictions = load_artifacts()
with st.sidebar:
    st.header("Experiment controls")
    names = list(report["models"])
    model_name = st.selectbox("Model", names, index=names.index(report["selected_model"]))
    info = report["models"][model_name]
    default = info["validation"]["threshold"]
    threshold = st.slider(
        "Signal score threshold", 0.0, 1.0, float(default), 0.01, key=f"threshold_{info['slug']}"
    )
    st.caption(f"Validation-selected threshold: {default:.2f}")
    st.divider()
    st.markdown(
        "**Signal**: simulated Higgs → ττ events.\n\n**Background**: other simulated processes with similar signatures."
    )
    st.caption("A model score ranks events. It is not a calibrated probability of a Higgs boson.")
    st.markdown("[Dataset & attribution](https://opendata.cern.ch/record/328)")
    st.markdown("[Source code](https://github.com/alexriderspy/higgs-signal-lab)")

scores = predictions[info["slug"]].to_numpy()
metrics = evaluate(predictions.label, scores, predictions.weight, threshold)
a, b, c, d = st.columns(4)
a.metric("HELD-OUT ROC AUC", f"{metrics['roc_auc']:.3f}")
b.metric("SIGNAL RECALL", f"{metrics['recall']:.1%}")
c.metric("SIGNAL PRECISION", f"{metrics['precision']:.1%}")
d.metric("WEIGHTED AMS", f"{metrics['ams']:.2f}")
st.caption(
    f"{report['sample_rows']:,} sampled events · {report['split_rows']['train']:,} train / {report['split_rows']['validation']:,} validation / {report['split_rows']['test']:,} test · seed {report['seed']}"
)
explore, compare, predict, methods = st.tabs(
    [
        "01 / Signal explorer",
        "02 / Model comparison",
        "03 / Score events",
        "04 / The physics & method",
    ]
)
COLORS = {"Background": "#536b85", "Higgs signal": "#78efcf"}

with explore:
    st.subheader("One threshold. Two competing goals.")
    st.write(
        "Lower the threshold to keep more signal. Raise it to reject more background. Watch both change."
    )
    left, right = st.columns([1.7, 1])
    with left:
        hist = pd.DataFrame(
            {
                "Score": scores,
                "Class": np.where(predictions.label.eq(1), "Higgs signal", "Background"),
            }
        )
        fig = px.histogram(
            hist,
            x="Score",
            color="Class",
            nbins=50,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map=COLORS,
            labels={"count": "Simulated event count"},
        )
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#ffc56c",
            annotation_text=f"threshold {threshold:.2f}",
        )
        fig.update_layout(height=360, legend_title_text="", margin={"t": 25, "b": 20})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        cm = metrics["confusion_matrix"]
        fig = px.imshow(
            cm,
            x=["Predicted background", "Predicted signal"],
            y=["Actual background", "Actual signal"],
            text_auto=True,
            color_continuous_scale=["#10232f", "#78efcf"],
            aspect="auto",
        )
        fig.update_layout(height=360, coloraxis_showscale=False, margin={"t": 25, "b": 20})
        st.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    a.metric("EXPECTED SIGNAL YIELD", f"{metrics['signal_yield']:.1f}")
    b.metric("EXPECTED BACKGROUND YIELD", f"{metrics['background_yield']:,.1f}")
    st.caption(
        "Confusion matrix uses event counts. Yields use simulation weights expanded to the original training-pool exposure; they are not literal counts of uploaded rows."
    )
    st.info(
        "The slider is for exploration. The recorded model and threshold were selected on validation data, before evaluating the test set. Optimizing this slider on test outcomes would invalidate that held-out claim."
    )

with compare:
    st.subheader("Same data. Three different approaches.")
    rows = []
    fig = go.Figure()
    for name, entry in report["models"].items():
        result = entry["test"]
        rows.append(
            {
                "Model": name,
                "Validation AMS": entry["validation"]["ams"],
                "Test ROC AUC": result["roc_auc"],
                "Test avg. precision": result["average_precision"],
                "Test recall": result["recall"],
                "Test precision": result["precision"],
                "Test AMS": result["ams"],
                "Threshold": result["threshold"],
            }
        )
        fpr, tpr, _ = roc_curve(predictions.label, predictions[entry["slug"]])
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=name, mode="lines"))
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, use_container_width=True)
    st.caption(
        f"Selected by validation AMS: {report['selected_model']}. This table uses each model's frozen validation-selected threshold, independent of the sidebar slider."
    )
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash", "color": "#536b85"})
    fig.update_layout(
        xaxis_title="False-positive rate", yaxis_title="True-positive rate", height=390
    )
    st.plotly_chart(fig, use_container_width=True)
    importance = pd.DataFrame(
        {
            "Feature": list(report["xgb_importance"]),
            "Importance": list(report["xgb_importance"].values()),
        }
    ).nlargest(10, "Importance")
    st.subheader("Which measured features did XGBoost use?")
    st.plotly_chart(
        px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#78efcf"],
        ),
        use_container_width=True,
    )
    st.caption(
        "Gain-based feature importance for the original 30 features, excluding added missingness indicators. Importance is not a causal explanation."
    )

with predict:
    st.subheader("Bring a batch of collision events.")
    st.write(
        "Upload a CSV containing all 30 feature columns, or try the real held-out examples included with this project."
    )
    examples = (ARTIFACTS / "example_events.csv").read_bytes()
    st.download_button("Download example CSV", examples, "example_events.csv", "text/csv")
    upload = st.file_uploader("Collision-event CSV (up to 20 MB / 50,000 rows)", type="csv")
    try:
        frame = (
            pd.read_csv(upload)
            if upload is not None
            else pd.read_csv(ARTIFACTS / "example_events.csv")
        )
        if len(frame) > 50000:
            raise ValueError("Please upload at most 50,000 events at a time.")
        features = feature_frame(frame)
        model = load_model(info["slug"])
        result = pd.DataFrame(
            {
                "Event": frame["EventId"] if "EventId" in frame else np.arange(1, len(frame) + 1),
                "Signal score": model.predict_proba(features)[:, 1],
            }
        )
        result["Prediction"] = np.where(
            result["Signal score"] >= threshold, "Signal candidate", "Background"
        )
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button(
            "Download scored events", result.to_csv(index=False), "scored_events.csv", "text/csv"
        )
        with st.expander("Inspect input features"):
            st.dataframe(features, hide_index=True)
    except (ValueError, TypeError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not score this CSV: {exc}")

with methods:
    st.subheader("What are we actually predicting?")
    st.write(
        "These events come from ATLAS detector simulations. Signal events contain a 125 GeV Higgs boson decaying into tau leptons. Background processes can leave similar measured signatures. The model learns to separate those labeled simulation classes."
    )
    st.markdown("""**A reproducible experiment**

1. Use only the original Kaggle training pool from CERN's extended release.
2. Take a deterministic stratified sample, then split 60% / 20% / 20%.
3. Use only the 30 physics measurements. Never train on IDs, labels, weights, or dataset membership.
4. Replace −999 with missing values. Fit median imputation and any scaling on training data only.
5. Compare logistic regression, XGBoost, and a small neural network.
6. Select each threshold and the winning model using validation AMS. Freeze them before test evaluation.

**AMS** measures expected signal significance using weighted signal and background yields, with the challenge regularizer of 10. Our sampled estimates are educational and are not official competition scores or evidence of a new discovery.
""")
    missing = pd.DataFrame(
        {
            "Feature": list(report["data_summary"]["missing_fraction"]),
            "Missing fraction": list(report["data_summary"]["missing_fraction"].values()),
        }
    )
    st.plotly_chart(
        px.bar(
            missing[missing["Missing fraction"] > 0].sort_values("Missing fraction"),
            x="Missing fraction",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#ffc56c"],
        ),
        use_container_width=True,
    )
    st.markdown(
        "[CERN dataset & DOI](https://opendata.cern.ch/record/328) · [Kaggle challenge](https://www.kaggle.com/competitions/higgs-boson) · Data: CC0-1.0. Neither ATLAS nor CERN endorses this project."
    )
