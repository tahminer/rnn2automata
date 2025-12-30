from __future__ import annotations

import torch
import torch.nn as nn


class APIRNN(nn.Module):
    """
    Simple LSTM classifier:
      Embedding -> LSTM -> masked max pool -> Linear -> logit
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        pad_idx: int,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T] int64
        returns logits: [B]
        """
        emb = self.embedding(x)           # [B,T,E]
        out, _ = self.lstm(emb)           # [B,T,H]

        # mask pads and pool
        mask = (x != self.pad_idx).unsqueeze(-1)  # [B,T,1]
        out = out.masked_fill(~mask, -1e9)
        pooled, _ = torch.max(out, dim=1)         # [B,H]
        logits = self.fc(pooled).squeeze(1)       # [B]
        return logits
