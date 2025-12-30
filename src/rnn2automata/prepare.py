from __future__ import annotations

from typing import Dict, List, Optional
from pathlib import Path
import json

import numpy as np
from sklearn.model_selection import train_test_split

PAD_TOKEN = "<PAD>"


def build_vocab(train_seqs: List[List[str]]) -> Dict[str, int]:
    """
    Build vocab only from train split to avoid leakage.
    """
    vocab: Dict[str, int] = {PAD_TOKEN: 0}
    nxt = 1
    for seq in train_seqs:
        for tok in seq:
            if tok not in vocab:
                vocab[tok] = nxt
                nxt += 1
    return vocab


def encode_pad_trunc(
    sequences: List[List[str]],
    vocab: Dict[str, int],
    max_len: int
) -> np.ndarray:
    pad_id = vocab[PAD_TOKEN]
    X = np.full((len(sequences), max_len), pad_id, dtype=np.int64)

    for i, seq in enumerate(sequences):
        ids = [vocab.get(tok, pad_id) for tok in seq]
        ids = ids[:max_len]
        if ids:
            X[i, :len(ids)] = np.asarray(ids, dtype=np.int64)
    return X


def prepare(
    sequences: List[List[str]],
    labels: List[int],
    out_npz: str,
    test_size: float = 0.2,
    seed: int = 0,
    max_len: Optional[int] = None,
) -> None:
    y = np.asarray(labels, dtype=np.int64)
    idx = np.arange(len(y))

    idx_tr, idx_te = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y
    )

    if max_len is None:
        max_len = int(max(len(s) for s in sequences))
    max_len = int(max_len)

    vocab = build_vocab([sequences[i] for i in idx_tr])
    X = encode_pad_trunc(sequences, vocab, max_len=max_len)

    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out,
        X=X,
        y=y,
        idx_train=idx_tr.astype(np.int64),
        idx_test=idx_te.astype(np.int64),
    )

    out_vocab = out.with_suffix(".vocab.json")
    out_meta = out.with_suffix(".meta.json")

    out_vocab.write_text(json.dumps(vocab, indent=2, sort_keys=True))
    meta = {
        "num_samples": int(len(y)),
        "max_len": int(max_len),
        "pad_token": PAD_TOKEN,
        "pad_idx": int(vocab[PAD_TOKEN]),
        "test_size": float(test_size),
        "seed": int(seed),
    }
    out_meta.write_text(json.dumps(meta, indent=2, sort_keys=True))
