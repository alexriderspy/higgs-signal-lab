"""CERN data ingestion. Labels, IDs, and simulation weights never become features."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

DATA_URL = "https://opendata.cern.ch/record/328/files/atlas-higgs-challenge-2014-v2.csv.gz"
FEATURES = [
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "DER_mass_vis",
    "DER_pt_h",
    "DER_deltaeta_jet_jet",
    "DER_mass_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_deltar_tau_lep",
    "DER_pt_tot",
    "DER_sum_pt",
    "DER_pt_ratio_lep_tau",
    "DER_met_phi_centrality",
    "DER_lep_eta_centrality",
    "PRI_tau_pt",
    "PRI_tau_eta",
    "PRI_tau_phi",
    "PRI_lep_pt",
    "PRI_lep_eta",
    "PRI_lep_phi",
    "PRI_met",
    "PRI_met_phi",
    "PRI_met_sumet",
    "PRI_jet_num",
    "PRI_jet_leading_pt",
    "PRI_jet_leading_eta",
    "PRI_jet_leading_phi",
    "PRI_jet_subleading_pt",
    "PRI_jet_subleading_eta",
    "PRI_jet_subleading_phi",
    "PRI_jet_all_pt",
]


def download(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        try:
            with urlopen(DATA_URL, timeout=120) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("The CSV contains no events.")
    result = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if np.isinf(result.to_numpy(dtype=float)).any():
        raise ValueError("Features must not contain infinity.")
    return result.replace(-999.0, np.nan)


def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "KaggleSet" in frame:
        # Keep the original 250k Kaggle training pool; leave challenge evaluation sets alone.
        frame = frame.loc[frame.KaggleSet.eq("t")].copy()
        frame["Weight"] = frame["KaggleWeight"]
    required = set(FEATURES + ["EventId", "Label", "Weight"])
    if not required.issubset(frame):
        raise ValueError(
            "Expected CERN release CSV or Kaggle training.csv with labels and weights."
        )
    if not frame.Label.isin(["s", "b"]).all() or frame.EventId.duplicated().any():
        raise ValueError("Labels must be s/b and EventId values must be unique.")
    if not np.isfinite(frame.Weight).all() or (frame.Weight < 0).any():
        raise ValueError("Event weights must be finite and nonnegative.")
    feature_frame(frame)
    return frame.reset_index(drop=True)
