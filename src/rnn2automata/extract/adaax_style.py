# src/rnn2automata/extract/adaax_style.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import json

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from rnn2automata.models.checkpoint import load_model
from rnn2automata.extract.render import build_compact_dot, write_and_render


@torch.no_grad()
def step_state(model, h, c, pooled, token_id: int):
    """
    Run ONE token through the trained LSTM, updating (h,c) and a max-pooled representation.
    model: APIRNN
    h,c: [num_layers, 1, hidden]
    pooled: [1, hidden]
    """
    x = torch.tensor([[int(token_id)]], dtype=torch.long, device=pooled.device)  # [1,1]
    emb = model.embedding(x)                                                     # [1,1,E]
    out, (h2, c2) = model.lstm(emb, (h, c))                                      # out [1,1,H]
    out_t = out[:, 0, :]                                                        # [1,H]
    pooled2 = torch.maximum(pooled, out_t)                                       # [1,H]
    return h2, c2, pooled2


def state_to_vec(h, c, pooled) -> torch.Tensor:
    """
    Convert recurrent state (h,c,pooled) to a single vector for clustering.
    """
    hv = h[:, 0, :].reshape(-1)
    cv = c[:, 0, :].reshape(-1)
    pv = pooled.reshape(-1)
    return torch.cat([hv, cv, pv], dim=0)


def topk_alphabet(X: np.ndarray, pad_idx: int, k: int) -> List[int]:
    """
    Choose top-k most frequent token IDs (excluding PAD) as alphabet.
    """
    flat = X.reshape(-1)
    flat = flat[flat != pad_idx]
    if flat.size == 0:
        return []
    vals, counts = np.unique(flat, return_counts=True)
    order = np.argsort(-counts)
    vals = vals[order]
    return [int(v) for v in vals[:k]]


def prune_and_renumber_dfa(
    q_init: int,
    q_out: List[int],
    q_delta: List[Dict[int, int]],
) -> Tuple[int, List[int], List[Dict[int, int]], Dict[int, int], List[int]]:
    """
    1) Prune unreachable states from q_init
    2) Renumber states with BFS order so start becomes q0
    Returns:
      new_init, new_out, new_delta, old2new, unreachable_removed
    """
    # reachable set
    stack = [q_init]
    reachable = {q_init}
    while stack:
        q = stack.pop()
        for dst in q_delta[q].values():
            if dst not in reachable:
                reachable.add(dst)
                stack.append(dst)

    # BFS order for stable renumbering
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
    """
    Writes:
      - {name}.json  (accuracy + confusion matrix)
      - {name}.txt   (classification report)
    Returns accuracy.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()
    rep = classification_report(y_true, y_pred, digits=4)

    (out / f"{name}.json").write_text(
        json.dumps({"accuracy": acc, "confusion_matrix": cm}, indent=2),
        encoding="utf-8",
    )
    (out / f"{name}.txt").write_text(rep, encoding="utf-8")
    return acc


def extract(
    model_path: str,
    npz_path: str,
    outdir: str,
    alphabet_top_k: int = 30,
    cluster_k: int = 25,
    n_traces: int = 1200,
    collect_every: int = 3,
    fidelity_sample_n: int = 800,  # (kept, but we now also evaluate on full test split)
    max_labels_per_edge: int = 8,
    seed: int = 0,
) -> None:
    """
    AdaAX-style extraction (pragmatic, thesis-friendly baseline):

    Steps:
      1) Choose an alphabet = top-K frequent tokens in dataset (excluding PAD).
      2) Collect many visited RNN states by replaying real sequences.
      3) Cluster state vectors into K abstract states.
      4) Define abstract transitions by stepping each abstract state with each symbol.
      5) Label abstract states (accept/reject) using the model's classifier head.
      6) Prune unreachable states, renumber so start is q0.
      7) Render DFA + write evaluation + save counterexamples.

    Outputs in outdir:
      - dfa.dot, dfa.png, dfa.pdf
      - report.json
      - eval_rnn_full_vs_true.(json/txt)
      - eval_rnn_projected_vs_true.(json/txt)
      - eval_dfa_vs_true.(json/txt)
      - counterexamples.json
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, vocab, _ = load_model(model_path, device)

    pad_idx = int(cfg["pad_idx"])
    max_len = int(cfg["max_len"])
    thr = float(cfg.get("threshold", 0.5))

    id2sym = {int(v): k for k, v in vocab.items()}

    data = np.load(npz_path)
    X: np.ndarray = data["X"]
    y_all: np.ndarray = data["y"]
    idx_test: np.ndarray = data["idx_test"]

    rng = np.random.default_rng(seed)

    # --- Build alphabet ---
    alphabet = topk_alphabet(X, pad_idx, alphabet_top_k)
    if not alphabet:
        raise RuntimeError("Alphabet is empty. Check that your prepared X is non-empty and pad_idx is correct.")
    alphabet_set = set(alphabet)

    # --- Collect visited states from real traces ---
    idx = rng.choice(len(X), size=min(n_traces, len(X)), replace=False)

    vecs: List[np.ndarray] = []
    raw_states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for i in idx:
        h = torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device)
        c = torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device)
        pooled = torch.full((1, model.lstm.hidden_size), -1e9, device=device)

        seq = X[i]
        T = min(max_len, int(seq.shape[0]))
        for t in range(T):
            tok = int(seq[t])
            h, c, pooled = step_state(model, h, c, pooled, tok)

            if (t % collect_every) == 0:
                vecs.append(state_to_vec(h, c, pooled).detach().cpu().numpy())
                raw_states.append((h.detach().cpu(), c.detach().cpu(), pooled.detach().cpu()))

    if not vecs:
        raise RuntimeError("No states collected. Try increasing n_traces or decreasing collect_every.")

    V = np.stack(vecs, axis=0)

    # --- Cluster states ---
    kmeans = MiniBatchKMeans(
        n_clusters=int(cluster_k),
        batch_size=4096,
        random_state=int(seed),
        n_init=10,  # more compatible than 'auto' across sklearn versions
    )
    labels = kmeans.fit_predict(V)

    exemplar_idx: Dict[int, int] = {}
    for i, lab in enumerate(labels):
        lab = int(lab)
        if lab not in exemplar_idx:
            exemplar_idx[lab] = i

    missing = [q for q in range(cluster_k) if q not in exemplar_idx]
    if missing:
        raise RuntimeError(f"Empty clusters: {missing}. Try smaller cluster_k, different seed, or more traces.")

    exemplars: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for q in range(cluster_k):
        hq, cq, pq = raw_states[exemplar_idx[q]]
        exemplars.append((hq.to(device), cq.to(device), pq.to(device)))

    # --- Define output labels for abstract states ---
    @torch.no_grad()
    def state_out(h, c, pooled) -> int:
        # classifier head on pooled
        logit = model.fc(pooled).squeeze(1)  # [1]
        p = torch.sigmoid(logit).item()
        return 1 if p >= thr else 0

    q_out = [state_out(*exemplars[q]) for q in range(cluster_k)]

    # --- Define transitions ---
    q_delta: List[Dict[int, int]] = [dict() for _ in range(cluster_k)]
    for q in range(cluster_k):
        hq, cq, pq = exemplars[q]
        for a in alphabet:
            h2, c2, p2 = step_state(model, hq, cq, pq, int(a))
            v2 = state_to_vec(h2, c2, p2).detach().cpu().numpy()[None, :]
            q2 = int(kmeans.predict(v2)[0])
            q_delta[q][int(a)] = q2

    # --- Define start state (empty prefix) ---
    h0 = torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device)
    c0 = torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device)
    p0 = torch.full((1, model.lstm.hidden_size), -1e9, device=device)
    v0 = state_to_vec(h0, c0, p0).detach().cpu().numpy()[None, :]
    q_init = int(kmeans.predict(v0)[0])

    # --- Helper: projection to the alphabet ---
    def project(seq_ids: np.ndarray) -> List[int]:
        return [int(t) for t in seq_ids if int(t) in alphabet_set]

    # --- RNN labeling ---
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

    # --- DFA labeling (runs on projected word) ---
    def dfa_label(seq_ids: np.ndarray) -> int:
        q = q_init
        for a in project(seq_ids):
            q = q_delta[q][a]
        return q_out[q]

    # --- Prune unreachable + renumber (start becomes q0) ---
    q_init, q_out, q_delta, old2new, unreachable_removed = prune_and_renumber_dfa(q_init, q_out, q_delta)

    # --- Evaluate on TEST split (this is your "evaluation step") ---
    y_true = [int(y_all[i]) for i in idx_test]
    y_rnn_full = [rnn_label_full(X[i]) for i in idx_test]
    y_rnn_proj = [rnn_label_projected(X[i]) for i in idx_test]
    y_dfa = [dfa_label(X[i]) for i in idx_test]

    rnn_full_acc = write_eval(outdir, "eval_rnn_full_vs_true", y_true, y_rnn_full)
    rnn_proj_acc = write_eval(outdir, "eval_rnn_projected_vs_true", y_true, y_rnn_proj)
    dfa_acc = write_eval(outdir, "eval_dfa_vs_true", y_true, y_dfa)

    fidelity_full = float(accuracy_score(y_rnn_full, y_dfa))
    fidelity_proj = float(accuracy_score(y_rnn_proj, y_dfa))

    # --- Save counterexamples (DFA != full RNN) ---
    counter: List[Dict[str, object]] = []
    for i in idx_test:
        if dfa_label(X[i]) != rnn_label_full(X[i]):
            toks = [id2sym.get(int(t), str(int(t))) for t in project(X[i])]
            counter.append(
                {
                    "index": int(i),
                    "true": int(y_all[i]),
                    "rnn_full": int(rnn_label_full(X[i])),
                    "dfa": int(dfa_label(X[i])),
                    "projected_sequence": toks[:80],
                }
            )
            if len(counter) >= 30:
                break

    # --- Render DFA with API names on edges ---
    sym_map = {int(a): id2sym.get(int(a), f"ID_{int(a)}") for a in alphabet}
    dot = build_compact_dot(
        q_init=q_init,
        q_out=q_out,
        q_delta=q_delta,
        id2sym=sym_map,
        max_labels_per_edge=max_labels_per_edge,
    )
    # engine="sfdp" makes big dense graphs a bit more readable than dot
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
        "states_after_prune": int(len(q_out)),
        "unreachable_states_removed": unreachable_removed,
        "q_init": int(q_init),  # after renumber => should be 0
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
    print("  Wrote:", str(out / "dfa.pdf"))
