from __future__ import annotations

from typing import List, Tuple
import pandas as pd

PAD_TOKEN = "<PAD>"


def load(csv_path: str) -> Tuple[List[List[str]], List[int]]:
    """
    MalBehavD-V1 format:
      - One row per sample
      - Columns: sha256, labels, and many timestep columns (API names or PAD)
    Returns:
      sequences: List[List[str]]
      labels:    List[int]
    """
    df = pd.read_csv(csv_path)

    if "labels" not in df.columns:
        raise ValueError("Expected a 'labels' column in MalBehavD CSV.")

    feature_cols = [
        c for c in df.columns
        if c not in ("sha256", "labels") and not str(c).startswith("Unnamed")
    ]
    if not feature_cols:
        raise ValueError("No timestep columns found (feature columns are empty).")

    seq_df = df[feature_cols].fillna(PAD_TOKEN).astype(str)
    sequences = seq_df.values.tolist()
    labels = df["labels"].astype(int).tolist()
    return sequences, labels
