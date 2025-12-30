# src/rnn2automata/cli.py
from __future__ import annotations

import argparse
from pathlib import Path


def cmd_prepare(args: argparse.Namespace) -> None:
    from prepare import prepare_dataset

    prepare_dataset(
        dataset=args.dataset,
        in_csv=args.in_path,
        out_npz=args.out_path,
        max_len=args.max_len,
        seed=args.seed,
    )


def cmd_train(args: argparse.Namespace) -> None:
    from rnn2automata.train.train_rnn import train

    train(
        npz_path=args.data,
        vocab_path=args.vocab,
        outdir=args.outdir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


def cmd_extract(args: argparse.Namespace) -> None:
    if args.method == "adaax":
        from rnn2automata.extract.adaax_style import extract as extract_adaax

        extract_adaax(
            model_path=args.model,
            npz_path=args.data,
            outdir=args.outdir,
            alphabet_top_k=args.alphabet_top_k,
            cluster_k=args.cluster_k,
            n_traces=args.n_traces,
            collect_every=args.collect_every,
            vote_m=args.vote_m,
            kmeans_batch=args.kmeans_batch,
            max_labels_per_edge=args.max_labels_per_edge,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown method: {args.method}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rnn2automata", description="Train RNNs and extract automata.")
    sub = p.add_subparsers(dest="cmd", required=True)

    # -----------------------
    # prepare
    # -----------------------
    p_prepare = sub.add_parser("prepare", help="Prepare dataset: CSV -> NPZ + vocab")
    p_prepare.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., malbehavd)")
    p_prepare.add_argument("--in", dest="in_path", type=str, required=True, help="Input CSV path")
    p_prepare.add_argument("--out", dest="out_path", type=str, required=True, help="Output NPZ path")
    p_prepare.add_argument("--max-len", type=int, default=153)
    p_prepare.add_argument("--seed", type=int, default=42)
    p_prepare.set_defaults(func=cmd_prepare)

    # -----------------------
    # train
    # -----------------------
    p_train = sub.add_parser("train", help="Train an RNN classifier")
    p_train.add_argument("--data", type=str, required=True, help="Prepared NPZ path")
    p_train.add_argument("--vocab", type=str, required=True, help="Vocab JSON path")
    p_train.add_argument("--outdir", type=str, required=True, help="Output dir for checkpoints")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=cmd_train)

    # -----------------------
    # extract
    # -----------------------
    p_extract = sub.add_parser("extract", help="Extract a DFA from a trained RNN")
    p_extract.add_argument("--method", type=str, default="adaax", choices=["adaax"])
    p_extract.add_argument("--model", type=str, required=True, help="Path to model.pt")
    p_extract.add_argument("--data", type=str, required=True, help="Prepared NPZ path")
    p_extract.add_argument("--outdir", type=str, required=True, help="Output dir for DFA artifacts")

    p_extract.add_argument("--alphabet-top-k", type=int, default=50)
    p_extract.add_argument("--cluster-k", type=int, default=25)

    # NEW / IMPORTANT
    p_extract.add_argument("--n-traces", type=int, default=8000,
                           help="How many sequences to sample for state collection.")
    p_extract.add_argument("--collect-every", type=int, default=1,
                           help="Collect a state every N real tokens (1 = every token).")
    p_extract.add_argument("--vote-m", type=int, default=30,
                           help="States per cluster per symbol for majority-vote transitions (1 = exemplar).")

    # Useful companions
    p_extract.add_argument("--kmeans-batch", type=int, default=4096,
                           help="MiniBatchKMeans batch size.")
    p_extract.add_argument("--seed", type=int, default=0)

    p_extract.add_argument("--max-labels-per-edge", type=int, default=8,
                           help="Graph compacting parameter.")
    p_extract.set_defaults(func=cmd_extract)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
