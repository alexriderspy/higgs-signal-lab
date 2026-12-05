# Higgs Signal Lab

**Particle physics × machine learning, built by Sreemanti Dey ([@alexriderspy](https://github.com/alexriderspy)).**

Classify simulated ATLAS collision events as Higgs → ττ signal or background. Compare logistic regression, XGBoost, and a small neural network, then interactively explore the trade-off between retaining signal and rejecting background.

This repository is private. No public app is deployed. The models are educational classifiers of simulation, not evidence of a new particle discovery.

## Run the demo

Python 3.12 is recommended. Trained artifacts and real held-out example events are included, so the dashboard runs without downloading the full dataset or retraining.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
pip install -e . --no-deps
streamlit run app.py
```

Open http://localhost:8501. On Windows, activate with `.venv\Scripts\activate`.

### What to explore

- **Signal explorer:** score distributions, a live threshold, confusion matrix, signal/background yields, and approximate median significance (AMS).
- **Model comparison:** frozen validation-selected thresholds, held-out ROC curves, precision/recall, and XGBoost feature importance.
- **Score events:** upload a CSV with the 30 physics features, or use the bundled real test examples; download scored results.
- **The physics & method:** simulated event semantics, preprocessing, missingness, and experiment design.

## Train from scratch

```bash
python -m higgslab.train --rows 60000
```

This downloads the approximately 63 MB gzip from CERN into `data/atlas.csv.gz`. CERN's extended release contains 818,238 labeled events. We retain only the 250,000 original Kaggle training events (`KaggleSet == 't'`) and use `KaggleWeight` for their expected-yield weights. Kaggle `training.csv` is also supported:

```bash
python -m higgslab.train --data /path/to/training.csv --rows 60000
# Train on the entire original training pool:
python -m higgslab.train --rows 0
```

The shipped experiment takes a deterministic stratified 60,000-event sample (seed 42), then divides it into 36,000 training / 12,000 validation / 12,000 test events. The neural network also uses an internal early-stopping split of the training partition. See `artifacts/report.json` for exact versions, source SHA-256, timings, and results. `artifacts/split_ids.csv` records reproducible split membership.

### Preprocessing and evaluation

- A fixed allowlist selects exactly 30 physics features. `EventId`, labels, `Weight`, `KaggleWeight`, and `KaggleSet` are excluded.
- The `-999` sentinel denotes unavailable or undefined measurements (e.g. a second jet when no second jet exists). Replace it with NaN and learn median imputation plus missingness indicators **only on training data**.
- Logistic regression and the neural network use training-fitted standardization; XGBoost does not require scaling.
- All three models train unweighted for an approachable baseline. ROC AUC, average precision, recall, precision, accuracy, and confusion matrices describe the sampled classification problem, not physical event prevalence.
- Physics yields and AMS use simulation weights. Each evaluation split's weights are multiplied by `250000 / split_size` to estimate yields at the original training-pool exposure. These sampled estimates have sampling uncertainty and are not official leaderboard results.
- Scan a fixed grid of 99 thresholds on **validation only**. Select the model with the highest validation AMS; freeze the model and threshold before test evaluation.
- AMS is `sqrt(2*((s+b+10)*log(1+s/(b+10))-s))`, where `s` and `b` are selected weighted signal/background yields.
- The dashboard slider explores test behavior; its settings do **not** change the recorded winner or frozen comparison table. Do not present a test-tuned threshold as an unbiased result.
- Model outputs are uncalibrated signal scores, not a physical discovery probability. Retrain and evaluate before using outside this simulation dataset.

## Included experiment results

| Model | Test ROC AUC | Test precision | Test recall | Test AMS |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8224 | 64.6% | 63.9% | 1.987 |
| XGBoost | 0.9039 | 94.8% | 25.0% | 2.862 |
| Neural network | 0.8999 | 91.1% | 39.2% | 2.970 |

Selected on validation: **XGBoost**. Values above use each model's own validation-selected threshold. A test-set lead does not change the preselected winner.

## Tests

```bash
ruff check .
pytest -q
```

Tests cover the AMS calculation, weighted yields, feature leakage protection, missing-value handling, split disjointness, validation selection, and Streamlit rendering/interactions. GitHub Actions runs these checks on pushes and pull requests.

## Files

```text
app.py                     Streamlit dashboard
src/higgslab/data.py        Download, schema validation, and feature selection
src/higgslab/train.py       Reproducible training and artifact generation
src/higgslab/metrics.py     Classification metrics and physics significance
artifacts/                 Three trained pipelines, metrics, held-out scores/examples
requirements.lock.txt      Exact tested Python dependencies
requirements.txt           Streamlit-host-compatible dependencies
notebooks/walkthrough.ipynb Guided exploration and evaluation
```

Only load joblib model artifacts from a trusted source. The app never accepts uploaded model files. Large source data, virtual environments, and credentials are excluded from Git.

## Data and attribution

- [Kaggle Higgs Boson Machine Learning Challenge](https://www.kaggle.com/competitions/higgs-boson/data)
- [CERN public dataset and documentation](https://opendata.cern.ch/record/328)
- ATLAS collaboration (2014), *Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014*, DOI: [10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8).
- The CERN release is CC0-1.0. Neither ATLAS nor CERN endorses this project.

Project code is MIT licensed. Upstream data retains its own license and attribution.
