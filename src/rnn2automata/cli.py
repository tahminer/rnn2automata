from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# VS Code "Run File" fix: ensure .../src is on sys.path
_THIS_FILE = Path(__file__).resolve()
_SRC_DIR = _THIS_FILE.parents[1]  # .../src
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from rnn2automata.prepare import prepare
from rnn2automata.datasets import load_malbehavd, load_generic_seq_csv
from rnn2automata.models.train import train as train_model
from rnn2automata.extract.adaax_style import extract as extract_adaax


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rnn2automata",
        description="Minimal RNN -> Automata toolkit (prepare/train/extract)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="Prepare dataset -> .npz + vocab/meta json")
    sp.add_argument("--dataset", choices=["malbehavd", "generic_seq_csv"], required=True)
    sp.add_argument("--in", dest="inp", required=True, help="Input CSV path")
    sp.add_argument("--out", required=True, help="Output NPZ path (e.g., data/processed/ds.npz)")
    sp.add_argument("--test-size", type=float, default=0.2)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--max-len", type=int, default=None)
    sp.add_argument("--sep", type=str, default=" ", help="(generic_seq_csv) token separator")

    st = sub.add_parser("train", help="Train APIRNN -> outputs/.../model.pt")
    st.add_argument("--data", required=True, help="Prepared .npz")
    st.add_argument("--vocab", required=True, help="Prepared .vocab.json")
    st.add_argument("--outdir", required=True, help="Output folder (contains model.pt)")
    st.add_argument("--epochs", type=int, default=20)
    st.add_argument("--batch-size", type=int, default=64)
    st.add_argument("--lr", type=float, default=1e-3)
    st.add_argument("--embed-dim", type=int, default=128)
    st.add_argument("--hidden-dim", type=int, default=128)
    st.add_argument("--num-layers", type=int, default=1)
    st.add_argument("--threshold", type=float, default=0.5)

    se = sub.add_parser("extract", help="Extract automaton from model")
    se.add_argument("--method", choices=["adaax"], required=True)
    se.add_argument("--model", required=True, help="Path to model.pt")
    se.add_argument("--data", required=True, help="Prepared .npz path")
    se.add_argument("--outdir", required=True, help="Output dir for DFA (dot/png/pdf/report.json)")
    se.add_argument("--alphabet-top-k", type=int, default=30)
    se.add_argument("--cluster-k", type=int, default=25)
    se.add_argument("--n-traces", type=int, default=1200)
    se.add_argument("--collect-every", type=int, default=3)
    se.add_argument("--fidelity-sample-n", type=int, default=800)
    se.add_argument("--max-labels-per-edge", type=int, default=8)
    se.add_argument("--seed", type=int, default=0)

    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)

    if args.cmd == "prepare":
        if args.dataset == "malbehavd":
            seqs, labels = load_malbehavd(args.inp)
        else:
            seqs, labels = load_generic_seq_csv(args.inp, sep=args.sep)

        prepare(
            sequences=seqs,
            labels=labels,
            out_npz=args.out,
            test_size=args.test_size,
            seed=args.seed,
            max_len=args.max_len,
        )

        print("Wrote:", args.out)
        print("Vocab:", str(Path(args.out).with_suffix(".vocab.json")))
        print("Meta :", str(Path(args.out).with_suffix(".meta.json")))
        return 0

    if args.cmd == "train":
        model_path = train_model(
            npz_path=args.data,
            vocab_path=args.vocab,
            outdir=args.outdir,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            threshold=args.threshold,
        )
        print("Saved model:", model_path)
        return 0

    if args.cmd == "extract":
        if args.method == "adaax":
            extract_adaax(
                model_path=args.model,
                npz_path=args.data,
                outdir=args.outdir,
                alphabet_top_k=args.alphabet_top_k,
                cluster_k=args.cluster_k,
                n_traces=args.n_traces,
                collect_every=args.collect_every,
                fidelity_sample_n=args.fidelity_sample_n,
                max_labels_per_edge=args.max_labels_per_edge,
                seed=args.seed,
            )
            print("Wrote DFA to:", args.outdir)
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
