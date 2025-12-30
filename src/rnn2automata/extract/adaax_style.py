# src/rnn2automata/extract/adaax_style.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Optional
import json

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from rnn2automata.models.checkpoint import load_model
from rnn2automata.extract.render import build_compact_dot, write_and_render


# -----------------------------
# Utilities
# -----------------------------

@torch.no_grad()
def step_state_single(model, h, c, pooled, token_id: int):
    """
    One-token step that MATCHES APIRNN.forward():
      - We still step the LSTM on the token
      - BUT: pooled max must IGNORE PAD positions (forward masks PAD to -1e9 before pooling)
    """
    token_id = int(token_id)
    x = torch.tensor([[token_id]], dtype=torch.long, device=pooled.device)  # [1,1]
    emb = model.embedding(x)                                                # [1,1,E]
    out, (h2, c2) = model.lstm(emb, (h, c))                                 # out [1,1,H]
    out_t = out[:, 0, :]                                                    # [1,H]

    if token_id == model.pad_idx:
        pooled2 = pooled
    else:
        pooled2 = torch.maximum(pooled, out_t)

    return h2, c2, pooled2


@torch.no_grad()
def step_state_batch(model, h, c, pooled, token_id: int):
    """
    Batch version:
      h,c: [L,B,H]
      pooled: [B,H]
      token_id: scalar symbol (same for all B)
    """
    token_id = int(token_id)
    B = pooled.shape[0]
    x = torch.full((B, 1), token_id, dtype=torch.long, device=pooled.device)  # [B,1]
    emb = model.embedding(x)                                                  # [B,1,E]
    out, (h2, c2) = model.lstm(emb, (h, c))                                   # out [B,1,H]
    out_t = out[:, 0, :]                                                      # [B,H]

    if token_id == model.pad_idx:
        pooled2 = pooled
    else:
        pooled2 = torch.maximum(pooled, out_t)

    return h2, c2, pooled2


def state_to_vec_batch(h: torch.Tensor, c: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
    """
    h,c: [L,B,H], pooled: [B,H]
    returns vec: [B, 2*L*H + H]
    """
    # [B, L*H]
    hv = h.permute(1, 0, 2).reshape(h.shape[1], -1)
    cv = c.permute(1, 0, 2).reshape(c.shape[1], -1)
    pv = pooled
    return torch.cat([hv, cv, pv], dim=1)


def topk_alphabet(X: np.ndarray, pad_idx: int, k: int) -> List[int]:
    flat = X.reshape(-1)
    flat = flat[flat != pad_idx]
    if flat.size == 0:
        return []
    vals, counts = np.unique(flat, return_counts=True)
    order = np.argsort(-counts)
    return [int(v) for v in vals[order][:k]]


def prune_and_renumber_dfa(
    q_init: int,
    q_out: List[int],
    q_delta: List[Dict[int, int]],
) -> Tuple[int, List[int], List[Dict[int, int]], Dict[int, int], List[int]]:
    # Reachable set
    stack = [q_init]
    reachable = {q_init}
    while stack:
        q = stack.pop()
        for dst in q_delta[q].values():
            if dst not in reachable:
                reachable.add(dst)
                stack.append(dst)

    # BFS order (start first)
    order: List[int] = []
    queue = [q_init]
    seen = {q_init}
    while queue:
        q = queue.pop(0)
        order.append(q)
        for dst in sorted(set(q_delta[q].values())):
            if dst in reachable and dst not in seen:
                seen.add(dst)
                queue.append(dst)

    old2new = {old: i for i, old in enumerate(order)}
    new_out = [q_out[old] for old in order]
    new_delta: List[Dict[int, int]] = []
    for old in order:
        trans = {int(a): old2new[int(dst)] for a, dst in q_delta[old].items() if int(dst) in old2new}
        new_delta.append(trans)

    unreachable_removed = sorted(set(range(len(q_out))) - reachable)
    new_init = 0
    return new_init, new_out, new_delta, old2new, unreachable_removed


def write_eval(outdir: str, name: str, y_true: List[int], y_pred: List[int]) -> float:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()
    rep = classification_report(y_true, y_pred, digits=4)

    (out / f"{name}.json").write_text(json.dumps({"accuracy": acc, "confusion_matrix": cm}, indent=2), encoding="utf-8")
    (out / f"{name}.txt").write_text(rep, encoding="utf-8")
    return acc


# -----------------------------
# Streaming state iterator
# -----------------------------

@torch.no_grad()
def iter_state_vectors(
    model,
    X: np.ndarray,
    idxs: np.ndarray,
    pad_idx: int,
    max_len: int,
    collect_every: int,
    device: str,
) -> Iterable[np.ndarray]:
    """
    Yields state vectors (numpy float32) for clustering.
    Uses PAD-aware pooling and stops on first PAD.
    """
    L = model.lstm.num_layers
    H = model.lstm.hidden_size

    for i in idxs:
        h = torch.zeros(L, 1, H, device=device)
        c = torch.zeros(L, 1, H, device=device)
        pooled = torch.full((1, H), -1e9, device=device)

        seq = X[i]
        T = min(max_len, int(seq.shape[0]))
        for t in range(T):
            tok = int(seq[t])
            if tok == pad_idx:
                break

            h, c, pooled = step_state_single(model, h, c, pooled, tok)

            if (t % collect_every) == 0:
                vec = state_to_vec_batch(h, c, pooled).squeeze(0)   # [D]
                yield vec.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def iter_state_with_vec(
    model,
    X: np.ndarray,
    idxs: np.ndarray,
    pad_idx: int,
    max_len: int,
    collect_every: int,
    device: str,
) -> Iterable[Tuple[np.ndarray, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """
    Yields (vec_np, (h_cpu,c_cpu,pooled_cpu)) for collecting per-cluster pools.
    """
    L = model.lstm.num_layers
    H = model.lstm.hidden_size

    for i in idxs:
        h = torch.zeros(L, 1, H, device=device)
        c = torch.zeros(L, 1, H, device=device)
        pooled = torch.full((1, H), -1e9, device=device)

        seq = X[i]
        T = min(max_len, int(seq.shape[0]))
        for t in range(T):
            tok = int(seq[t])
            if tok == pad_idx:
                break

            h, c, pooled = step_state_single(model, h, c, pooled, tok)

            if (t % collect_every) == 0:
                vec = state_to_vec_batch(h, c, pooled).squeeze(0)   # [D]
                vec_np = vec.detach().cpu().numpy().astype(np.float32)

                # store the exact recurrent tensors (CPU) only for a small reservoir later
                yield vec_np, (h.detach().cpu(), c.detach().cpu(), pooled.detach().cpu())


# -----------------------------
# Main extraction
# -----------------------------

def extract(
    model_path: str,
    npz_path: str,
    outdir: str,
    alphabet_top_k: int = 50,
    cluster_k: int = 25,
    n_traces: int = 8000,
    collect_every: int = 1,
    vote_m: int = 30,                 # NEW: majority-vote sample size
    kmeans_batch: int = 4096,
    max_labels_per_edge: int = 8,
    seed: int = 0,
) -> None:
    """
    AdaAX-style DFA extraction with two critical upgrades:
      1) PAD-aware max-pooling (matches APIRNN.forward exactly)
      2) Majority-vote transitions (vote_m states per cluster per symbol)

    Outputs in outdir:
      - dfa.dot / dfa.pdf / dfa.png
      - report.json
      - eval_* files
      - counterexamples.json
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, vocab, _ = load_model(model_path, device)
    model.eval()

    pad_idx = int(cfg["pad_idx"])
    max_len = int(cfg["max_len"])
    thr = float(cfg.get("threshold", 0.5))

    id2sym = {int(v): k for k, v in vocab.items()}

    data = np.load(npz_path)
    X: np.ndarray = data["X"]
    y_all: np.ndarray = data["y"]
    idx_test: np.ndarray = data["idx_test"]

    rng = np.random.default_rng(seed)

    # Alphabet
    alphabet = topk_alphabet(X, pad_idx, alphabet_top_k)
    if not alphabet:
        raise RuntimeError("Alphabet is empty. Check pad_idx and your prepared data.")
    alphabet_set = set(alphabet)

    # Choose which traces to use
    idxs = rng.choice(len(X), size=min(int(n_traces), len(X)), replace=False)

    # -----------------------------
    # Pass 1: fit KMeans streaming
    # -----------------------------
    # We need at least cluster_k samples for the first partial_fit call.
    vec_iter = iter_state_vectors(model, X, idxs, pad_idx, max_len, collect_every, device)
    buf: List[np.ndarray] = []
    kmeans = MiniBatchKMeans(
        n_clusters=int(cluster_k),
        batch_size=int(kmeans_batch),
        random_state=int(seed),
        n_init=10,
    )

    fitted_any = False
    for v in vec_iter:
        buf.append(v)
        if (not fitted_any) and (len(buf) >= int(cluster_k)):
            kmeans.partial_fit(np.stack(buf, axis=0))
            fitted_any = True
            buf.clear()
        elif fitted_any and (len(buf) >= int(kmeans_batch)):
            kmeans.partial_fit(np.stack(buf, axis=0))
            buf.clear()

    if not fitted_any:
        raise RuntimeError(
            f"Not enough collected states to fit kmeans: got {len(buf)} < cluster_k={cluster_k}. "
            "Increase n_traces or set collect_every smaller."
        )
    if buf:
        kmeans.partial_fit(np.stack(buf, axis=0))
        buf.clear()

    centers = kmeans.cluster_centers_.astype(np.float32)

    # -----------------------------
    # Pass 2: build per-cluster reservoirs for voting
    # -----------------------------
    pools: List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [[] for _ in range(cluster_k)]
    seen = np.zeros(cluster_k, dtype=np.int64)

    # Also keep the nearest exemplar to each center (safety)
    best_dist = np.full(cluster_k, np.inf, dtype=np.float64)
    exemplars: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [None for _ in range(cluster_k)]

    for vec_np, state_cpu in iter_state_with_vec(model, X, idxs, pad_idx, max_len, collect_every, device):
        q = int(kmeans.predict(vec_np[None, :])[0])

        # update nearest exemplar to center
        d = float(np.sum((vec_np - centers[q]) ** 2))
        if d < best_dist[q]:
            best_dist[q] = d
            exemplars[q] = state_cpu

        # reservoir sampling into pools[q] of size vote_m
        seen[q] += 1
        if vote_m <= 1:
            # old behavior: keep just one exemplar (nearest or first)
            if not pools[q]:
                pools[q].append(state_cpu)
        else:
            if len(pools[q]) < vote_m:
                pools[q].append(state_cpu)
            else:
                # replace with prob vote_m/seen
                j = rng.integers(0, seen[q])
                if j < vote_m:
                    pools[q][int(j)] = state_cpu

    # ensure every used cluster has at least 1 state
    for q in range(cluster_k):
        if not pools[q] and exemplars[q] is not None:
            pools[q] = [exemplars[q]]

    # It is fine if some clusters remain empty; they will be unreachable and pruned.
    # But we must be careful when defining transitions from empty clusters (skip them).
    nonempty_clusters = [q for q in range(cluster_k) if pools[q]]

    # -----------------------------
    # Define outputs q_out via majority vote
    # -----------------------------
    @torch.no_grad()
    def pooled_to_label(pooled_batch: torch.Tensor) -> np.ndarray:
        logits = model.fc(pooled_batch).squeeze(1)       # [B]
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        return (probs >= thr).astype(np.int64)

    q_out = [0 for _ in range(cluster_k)]
    for q in nonempty_clusters:
        pooled_batch = torch.cat([st[2] for st in pools[q]], dim=0).to(device)  # [B,H]
        labs = pooled_to_label(pooled_batch)
        q_out[q] = int(np.round(labs.mean()))  # majority vote

    # -----------------------------
    # Define transitions q_delta via majority vote over vote_m states
    # -----------------------------
    q_delta: List[Dict[int, int]] = [dict() for _ in range(cluster_k)]

    for q in nonempty_clusters:
        # Stack states for this cluster to batch
        hs = torch.cat([st[0] for st in pools[q]], dim=1).to(device)   # st[0] is [L,1,H] -> concat on B => [L,B,H]
        cs = torch.cat([st[1] for st in pools[q]], dim=1).to(device)   # [L,B,H]
        ps = torch.cat([st[2] for st in pools[q]], dim=0).to(device)   # [B,H]

        for a in alphabet:
            h2, c2, p2 = step_state_batch(model, hs, cs, ps, int(a))
            vec2 = state_to_vec_batch(h2, c2, p2).detach().cpu().numpy().astype(np.float32)  # [B,D]
            q2s = kmeans.predict(vec2).astype(int)

            # majority vote next state
            vals, cnts = np.unique(q2s, return_counts=True)
            q_next = int(vals[np.argmax(cnts)])
            q_delta[q][int(a)] = q_next

    # For empty clusters, define transitions as self-loop (will be pruned if unreachable)
    for q in range(cluster_k):
        if q not in nonempty_clusters:
            for a in alphabet:
                q_delta[q][int(a)] = q

    # -----------------------------
    # Start state from empty prefix
    # -----------------------------
    L = model.lstm.num_layers
    H = model.lstm.hidden_size
    h0 = torch.zeros(L, 1, H, device=device)
    c0 = torch.zeros(L, 1, H, device=device)
    p0 = torch.full((1, H), -1e9, device=device)
    v0 = state_to_vec_batch(h0, c0, p0).detach().cpu().numpy().astype(np.float32)
    q_init = int(kmeans.predict(v0)[0])

    # -----------------------------
    # Labeling functions for eval
    # -----------------------------
    def project(seq_ids: np.ndarray) -> List[int]:
        return [int(t) for t in seq_ids if int(t) in alphabet_set and int(t) != pad_idx]

    @torch.no_grad()
    def rnn_label_full(seq_ids: np.ndarray) -> int:
        x = torch.full((1, max_len), pad_idx, dtype=torch.long, device=device)
        ids = [int(t) for t in seq_ids[:max_len]]
        if ids:
            x[0, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        p = torch.sigmoid(model(x)).item()
        return 1 if p >= thr else 0

    @torch.no_grad()
    def rnn_label_projected(seq_ids: np.ndarray) -> int:
        w = project(seq_ids)
        x = torch.full((1, max_len), pad_idx, dtype=torch.long, device=device)
        if w:
            x[0, :min(len(w), max_len)] = torch.tensor(w[:max_len], dtype=torch.long, device=device)
        p = torch.sigmoid(model(x)).item()
        return 1 if p >= thr else 0

    def dfa_label(seq_ids: np.ndarray) -> int:
        q = q_init
        for a in project(seq_ids):
            q = q_delta[q][a]
        return q_out[q]

    # -----------------------------
    # Prune unreachable + renumber
    # -----------------------------
    q_init, q_out, q_delta, old2new, unreachable_removed = prune_and_renumber_dfa(q_init, q_out, q_delta)

    # -----------------------------
    # Evaluate on TEST split
    # -----------------------------
    y_true = [int(y_all[i]) for i in idx_test]
    y_rnn_full = [rnn_label_full(X[i]) for i in idx_test]
    y_rnn_proj = [rnn_label_projected(X[i]) for i in idx_test]
    y_dfa = [dfa_label(X[i]) for i in idx_test]

    rnn_full_acc = write_eval(outdir, "eval_rnn_full_vs_true", y_true, y_rnn_full)
    rnn_proj_acc = write_eval(outdir, "eval_rnn_projected_vs_true", y_true, y_rnn_proj)
    dfa_acc = write_eval(outdir, "eval_dfa_vs_true", y_true, y_dfa)

    fidelity_full = float(accuracy_score(y_rnn_full, y_dfa))
    fidelity_proj = float(accuracy_score(y_rnn_proj, y_dfa))

    # Counterexamples (DFA != full RNN)
    counter: List[Dict[str, object]] = []
    for i in idx_test:
        r = int(rnn_label_full(X[i]))
        d = int(dfa_label(X[i]))
        if d != r:
            toks = [id2sym.get(int(t), str(int(t))) for t in project(X[i])]
            counter.append(
                {
                    "index": int(i),
                    "true": int(y_all[i]),
                    "rnn_full": r,
                    "dfa": d,
                    "projected_sequence": toks[:80],
                }
            )
            if len(counter) >= 50:
                break

    # Render
    sym_map = {int(a): id2sym.get(int(a), f"ID_{int(a)}") for a in alphabet}
    dot = build_compact_dot(
        q_init=q_init,
        q_out=q_out,
        q_delta=q_delta,
        id2sym=sym_map,
        max_labels_per_edge=max_labels_per_edge,
    )
    write_and_render(dot, outdir, prefix="dfa", engine="sfdp")

    report = {
        "model_path": str(model_path),
        "npz_path": str(npz_path),
        "device": device,
        "alphabet_top_k": int(alphabet_top_k),
        "alphabet_size": int(len(alphabet)),
        "cluster_k": int(cluster_k),
        "n_traces": int(n_traces),
        "collect_every": int(collect_every),
        "vote_m": int(vote_m),
        "states_after_prune": int(len(q_out)),
        "unreachable_states_removed": unreachable_removed,
        "q_init": int(q_init),
        "rnn_full_test_acc": float(rnn_full_acc),
        "rnn_projected_test_acc": float(rnn_proj_acc),
        "dfa_test_acc": float(dfa_acc),
        "fidelity_full": float(fidelity_full),
        "fidelity_projected": float(fidelity_proj),
        "counterexamples_saved": int(len(counter)),
    }

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    (out / "counterexamples.json").write_text(json.dumps(counter, indent=2), encoding="utf-8")

    print("Extraction done.")
    print("  DFA states (after prune):", len(q_out))
    print("  DFA test acc vs true     :", dfa_acc)
    print("  Fidelity (full RNN)      :", fidelity_full)
    print("  Fidelity (projected RNN) :", fidelity_proj)
    print("  Wrote:", str(out / "dfa.pdf"))
