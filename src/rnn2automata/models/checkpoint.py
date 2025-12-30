from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
from .api_rnn import APIRNN


def save_model(
    path: str,
    model: APIRNN,
    config: Dict[str, Any],
    vocab: Dict[str, int],
    metrics: Dict[str, Any],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "vocab": vocab,
            "metrics": metrics,
        },
        path,
    )


def load_model(path: str, device: str) -> Tuple[APIRNN, Dict[str, Any], Dict[str, int], Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device)
    vocab = ckpt["vocab"]
    cfg = ckpt["config"]

    model = APIRNN(
        vocab_size=len(vocab),
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        pad_idx=cfg["pad_idx"],
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg, vocab, ckpt.get("metrics", {})
