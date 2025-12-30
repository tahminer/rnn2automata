from __future__ import annotations

from pathlib import Path
from collections import defaultdict
from graphviz import Source


def build_compact_dot(
    q_init: int,
    q_out: list[int],
    q_delta: list[dict[int, int]],
    id2sym: dict[int, str],
    max_labels_per_edge: int = 8,
) -> str:
    merged = defaultdict(list)
    for src in range(len(q_delta)):
        for a, dst in q_delta[src].items():
            merged[(src, dst)].append(id2sym.get(a, str(a)))

    def shorten(lbls: list[str]) -> str:
        lbls = sorted(set(lbls))
        if len(lbls) <= max_labels_per_edge:
            return "\\n".join(lbls)
        return "\\n".join(lbls[:max_labels_per_edge]) + f"\\n...(+{len(lbls)-max_labels_per_edge})"

    lines = [
        "digraph dfa {",
        "rankdir=LR;",
        '__start0 [shape=none,label=""];',
        f"__start0 -> q{q_init};",
    ]

    for q, out in enumerate(q_out):
        shape = "doublecircle" if out == 1 else "circle"
        lines.append(f'q{q} [shape={shape}, label="q{q}"];')

    for (src, dst), lbls in merged.items():
        lines.append(f'q{src} -> q{dst} [label="{shorten(lbls)}"];')

    lines.append("}")
    return "\n".join(lines)


def write_and_render(dot: str, outdir: str, prefix: str = "dfa", engine: str = "sfdp") -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    (out / f"{prefix}.dot").write_text(dot, encoding="utf-8")

    src = Source(dot, engine=engine)
    src.render(str(out / prefix), format="png", cleanup=True)
    src.render(str(out / prefix), format="pdf", cleanup=True)
