"""
Comb / ladder plots for the rkTest experiments.

One figure per kind (comb, ladder), two panels (backward error and solver
error), one line per (solver, rank strategy).  On the ladder figure, gray
lines give the cumulative comb sum  sum_{j <= k} comb_j  for the same
(solver, strategy): the error the ladder would show if the per-stage errors
of the comb simply added up (each comb stage j >= 1 carries only stage j's
error; stage 0 is the input compression).

Usable from rkTest.py (plot_comb_ladder(rows, ...)) or standalone on a saved
CSV:   python plot_comb_ladder.py comb_ladder_<tag>.csv
"""
import csv
import os
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PANELS = (("backward_err", r"backward error  $\|\tilde A_k - A\| / \|A\|$"),
          ("solver_err",   r"solver error  $\|I - \tilde A_k^{-1} A\|$"))
STYLE = {("RB", "constant"):     dict(color="C0", ls="--", marker="o"),
         ("RB", "order"):        dict(color="C0", ls="-",  marker="o"),
         ("Thomas", "constant"): dict(color="C3", ls="--", marker=".", ms=4),
         ("Thomas", "order"):    dict(color="C3", ls="-",  marker=".", ms=4)}
LABEL = {"constant": "constant", "order": "geometric order"}


def _series(rows, kind, sv, st, col):
    rr = sorted((r for r in rows if r["kind"] == kind and r["solver"] == sv
                 and r["strategy"] == st and r[col] is not None),
                key=lambda r: r["eliminated"])
    return np.array([r["eliminated"] for r in rr]), np.array([r[col] for r in rr], float)


def plot_comb_ladder(rows, out_dir, tag, title):
    """rows: dicts with solver, kind, strategy, eliminated, backward_err,
    solver_err (as written by rkTest.py).  Writes <kind>_<tag>.png."""
    paths = []
    for kind in ("comb", "ladder"):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        for ax, (col, ptitle) in zip(axs, PANELS):
            for (sv, st), sty in STYLE.items():
                x, y = _series(rows, kind, sv, st, col)
                ax.semilogy(x, y, label=f"{sv} {LABEL[st]}", **sty)
                if kind == "ladder":
                    xc, yc = _series(rows, "comb", sv, st, col)
                    gsty = dict(sty, color="0.6", alpha=0.9, zorder=1)
                    ax.semilogy(xc, np.cumsum(yc), **gsty)
            ax.set_xlabel("eliminated slabs")
            ax.set_title(ptitle)
            ax.grid(True, which="both", alpha=0.3)
        handles, labels = axs[0].get_legend_handles_labels()
        if kind == "ladder":
            handles.append(Line2D([], [], color="0.6"))
            labels.append(r"gray: cumulative comb sum $\Sigma_{j\leq k}\,$comb$_j$")
        axs[0].legend(handles, labels, fontsize=8)
        fig.suptitle(f"{kind}: {title}")
        fig.tight_layout()
        png = os.path.join(out_dir, f"{kind}_{tag}.png")
        fig.savefig(png, dpi=200)
        plt.close(fig)
        paths.append(png)
    return paths


def read_rows(csv_path):
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            for k in ("stage", "eliminated", "rank", "rank_min"):
                if r.get(k) not in (None, ""):
                    r[k] = int(r[k])
            for k in ("backward_err", "solver_err", "forward_err"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            rows.append(r)
    return rows


if __name__ == "__main__":
    matplotlib.use("Agg")
    path = os.path.abspath(sys.argv[1])
    tag = os.path.basename(path)[len("comb_ladder_"):-len(".csv")]
    title = sys.argv[2] if len(sys.argv) > 2 else tag
    for p in plot_comb_ladder(read_rows(path), os.path.dirname(path), tag, title):
        print("wrote", p)
