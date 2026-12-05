"""Run with python -m higgslab.train --data data/atlas.csv.gz --rows 60000."""

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from higgslab.data import DATA_URL, FEATURES, download, feature_frame, load_data, sha256
from higgslab.metrics import evaluate, threshold_curve


def models(seed):
    return {
        "Logistic regression": make_pipeline(
            SimpleImputer(add_indicator=True),
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=seed),
        ),
        "XGBoost": make_pipeline(
            SimpleImputer(add_indicator=True),
            XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.9,
                n_jobs=2,
                random_state=seed,
                eval_metric="logloss",
            ),
        ),
        "Neural network": make_pipeline(
            SimpleImputer(add_indicator=True),
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=100,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=seed,
            ),
        ),
    }


def train(data_path: Path, output: Path, rows=60000, seed=42):
    source = load_data(data_path)
    pool_size = len(source)
    if rows and rows < len(source):
        source, _ = train_test_split(
            source, train_size=rows, stratify=source.Label, random_state=seed
        )
    if len(source) < 1000:
        raise ValueError("Use at least 1000 events for training and evaluation.")
    train_df, held = train_test_split(
        source, test_size=0.4, stratify=source.Label, random_state=seed
    )
    val_df, test_df = train_test_split(held, test_size=0.5, stratify=held.Label, random_state=seed)
    output.mkdir(parents=True, exist_ok=True)
    X = {
        name: feature_frame(df)
        for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]
    }
    y = {
        name: df.Label.eq("s").astype(int).to_numpy()
        for name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]
    }
    # Expected yields at a common exposure: expand each uniformly sampled split back to the 250k pool.
    weights = {
        name: df.Weight.to_numpy() * pool_size / len(df)
        for name, df in [("validation", val_df), ("test", test_df)]
    }
    report = {
        "seed": seed,
        "source": DATA_URL,
        "source_sha256": sha256(data_path),
        "pool_rows": pool_size,
        "sample_rows": len(source),
        "split_rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "features": FEATURES,
        "models": {},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "selection": "Highest validation AMS on a fixed 99-threshold grid. Test never used for selection.",
        "weighting": "Unweighted training and classification metrics; event-weighted AMS, scaled to original training-pool exposure.",
    }
    predictions = pd.DataFrame(
        {"EventId": test_df.EventId.to_numpy(), "label": y["test"], "weight": weights["test"]}
    )
    fitted = {}
    for name, model in models(seed).items():
        print(f"Training {name} on {len(train_df):,} events...", flush=True)
        start = time.perf_counter()
        with threadpool_limits(limits=2):
            model.fit(X["train"], y["train"])
            val_scores = model.predict_proba(X["validation"])[:, 1]
            test_scores = model.predict_proba(X["test"])[:, 1]
        curve = threshold_curve(y["validation"], val_scores, weights["validation"])
        best = max(curve, key=lambda point: point["ams"])
        threshold = best["threshold"]
        slug = name.lower().replace(" ", "_")
        joblib.dump(model, output / f"{slug}.joblib")
        predictions[slug] = test_scores
        report["models"][name] = {
            "slug": slug,
            "seconds": time.perf_counter() - start,
            "validation": evaluate(y["validation"], val_scores, weights["validation"], threshold),
            "test": evaluate(y["test"], test_scores, weights["test"], threshold),
            "validation_threshold_curve": curve,
        }
        fitted[name] = model
        print(
            f"  validation AMS {best['ams']:.3f}, test AUC {report['models'][name]['test']['roc_auc']:.4f}",
            flush=True,
        )
    winner = max(report["models"], key=lambda name: report["models"][name]["validation"]["ams"])
    report["selected_model"] = winner
    # Compact real held-out events, no synthetic showcase examples.
    test_df[FEATURES].head(30).to_csv(output / "example_events.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(
        {
            "split": ["train"] * len(train_df)
            + ["validation"] * len(val_df)
            + ["test"] * len(test_df),
            "EventId": np.concatenate([train_df.EventId, val_df.EventId, test_df.EventId]),
        }
    ).to_csv(output / "split_ids.csv", index=False)
    importance = (
        fitted["XGBoost"].named_steps["xgbclassifier"].feature_importances_[: len(FEATURES)]
    )
    report["xgb_importance"] = dict(zip(FEATURES, map(float, importance)))
    report["data_summary"] = {
        "signal_fraction": float(source.Label.eq("s").mean()),
        "missing_fraction": feature_frame(source).isna().mean().to_dict(),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Selected on validation: {winner}. Artifacts saved to {output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/atlas.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--rows",
        type=int,
        default=60000,
        help="Stratified sample size; 0 uses all original training events",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.rows < 0:
        parser.error("--rows must be nonnegative")
    train(download(args.data), args.output, args.rows, args.seed)


if __name__ == "__main__":
    main()
