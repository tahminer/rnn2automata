from __future__ import annotations

from typing import List, Tuple
import pandas as pd


def load(csv_path: str, sep: str = " ") -> Tuple[List[List[str]], List[int]]:
    """
    Generic CSV format:
      - column 'sequence': tokens joined by sep (e.g., "NtOpenFile NtClose ...")
      - column 'label': integer label
    """
    df = pd.read_csv(csv_path)
    if "sequence" not in df.columns or "label" not in df.columns:
        raise ValueError("generic_seq_csv expects columns: 'sequence' and 'label'.")

    sequences = [str(s).split(sep) for s in df["sequence"].tolist()]
    labels = df["label"].astype(int).tolist()
    return sequences, labels
