from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .api_rnn import APIRNN
from .checkpoint import save_model


class NpzDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, indices: np.ndarray):
        self.X = X[indices]
        self.y = y[indices].astype(np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return (
            torch.tensor(self.X[i], dtype=torch.long),
            torch.tensor(self.y[i], dtype=torch.float32),
        )


def train(
    npz_path: str,
    vocab_path: str,
    outdir: str,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_layers: int = 1,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    threshold: float = 0.5,
) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = np.load(npz_path)
    X, y = data["X"], data["y"]
    idx_tr, idx_te = data["idx_train"], data["idx_test"]

    vocab = json.loads(Path(vocab_path).read_text())
    pad_idx = int(vocab["<PAD>"])

    train_dl = DataLoader(NpzDataset(X, y, idx_tr), batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(NpzDataset(X, y, idx_te), batch_size=batch_size, shuffle=False)

    model = APIRNN(len(vocab), embed_dim, hidden_dim, num_layers, pad_idx).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = torch.nn.BCEWithLogitsLoss()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss, correct, n = 0.0, 0, 0

        for xb, yb in tqdm(train_dl, desc=f"Epoch {ep}/{epochs}"):
            xb, yb = xb.to(device), yb.to(device)

            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

            total_loss += loss.item() * xb.size(0)
            preds = (torch.sigmoid(logits) >= threshold).float()
            correct += (preds == yb).sum().item()
            n += xb.size(0)

        print(f"  train loss={total_loss/n:.4f} acc={correct/n:.4f}")

    # test
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for xb, yb in test_dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            preds = (torch.sigmoid(logits) >= threshold).float()
            correct += (preds == yb).sum().item()
            n += xb.size(0)

    test_acc = correct / max(n, 1)
    print("Test acc:", test_acc)

    cfg = {
        "embed_dim": int(embed_dim),
        "hidden_dim": int(hidden_dim),
        "num_layers": int(num_layers),
        "pad_idx": int(pad_idx),
        "max_len": int(X.shape[1]),
        "threshold": float(threshold),
    }

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = str(out / "model.pt")
    save_model(model_path, model, cfg, vocab, metrics={"test_acc": float(test_acc), "device": device})
    return model_path
