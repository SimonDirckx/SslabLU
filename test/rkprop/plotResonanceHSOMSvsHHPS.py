"""
2D: error vs distance to a Dirichlet resonance, HSOMS (normalized nested
dissection on SOMS) vs HHPS (nested dissection on HPS).

Runs helmholtzHSOMSvsHHPS.py at kh = k0 + delta, k0 = pi*sqrt(m^2+n^2) the
unit-square Dirichlet resonance closest to --kh0, for delta = 1e-1 ... 1e-8
(down to about sqrt(machine eps)), collects the relative l2 skeleton errors,
and writes a CSV and a semilog-y plot next to this script.

    python test/rkprop/plotResonanceHSOMSvsHHPS.py [--p 12 --nb 32 --kh0 150]
    python test/rkprop/plotResonanceHSOMSvsHHPS.py --from-csv resonanceH2D_p12_nb32.csv
"""

import os
import re
import sys
import argparse
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "helmholtzHSOMSvsHHPS.py")

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=12)
ap.add_argument("--nb", type=int, default=32, help="boxes per side (power of 2)")
ap.add_argument("--kh0", type=float, default=150.)
ap.add_argument("--p-factor", type=float, default=np.sqrt(2.0))
ap.add_argument("--kmin", type=int, default=1, help="largest delta = 10^-kmin")
ap.add_argument("--kmax", type=int, default=8, help="smallest delta = 10^-kmax")
ap.add_argument("--backend", choices=["torch", "scipy"], default="torch")
ap.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
ap.add_argument("--expl-inverse", action="store_true",
                help="HSOMS with explicit D^-1 (passed to helmholtzHSOMSvsHHPS.py)")
ap.add_argument("--from-csv", default=None, help="only re-plot an existing CSV")
args = ap.parse_args()

# closest Dirichlet resonance of the unit square
M = int(args.kh0 / np.pi) + 3
s_best = min((m * m + n * n for m in range(1, M) for n in range(1, M)),
             key=lambda s: abs(np.pi * np.sqrt(s) - args.kh0))
k0 = float(np.pi * np.sqrt(s_best))

# sanity checks on the sweep kh = k0 + delta, delta in [10^-kmax, 10^-kmin]
deltas = 10.0 ** -np.arange(args.kmin, args.kmax + 1, dtype=float)
d_hi, d_lo = deltas.max(), deltas.min()
M2 = int((k0 + 2 * d_hi) / np.pi) + 2
res_all = np.unique(np.round([np.pi * np.sqrt(m * m + n * n)
                              for m in range(1, M2) for n in range(1, M2)], 12))
others = res_all[np.abs(res_all - k0) > 1e-10]          # all resonances except the target
inside = others[(others >= k0 + d_lo) & (others <= k0 + d_hi)]
if len(inside):
    sys.stderr.write(f"WARNING: {len(inside)} other Dirichlet resonance(s) inside the swept range "
                     f"kh in [{k0 + d_lo:.12g}, {k0 + d_hi:.12g}]: "
                     + ", ".join(f"{r:.12g}" for r in inside) + "\n")
for d in deltas:
    kh_ = k0 + d
    near = others[np.argmin(np.abs(others - kh_))]
    if abs(kh_ - near) < d:
        sys.stderr.write(f"WARNING: {'starting ' if d == d_hi else ''}kh = k0 + {d:.0e} = {kh_:.12g} "
                         f"is closer to the resonance {near:.12g} (distance {abs(kh_ - near):.2e}) "
                         f"than to the target k0 = {k0:.12g}\n")
sys.stderr.flush()

tag = f"p{args.p}_nb{args.nb}" + ("_inv" if args.expl_inverse else "")
csv = args.from_csv or os.path.join(HERE, f"resonanceH2D_{tag}.csv")
png = os.path.join(HERE, f"resonanceH2D_{tag}.png")

# name n_i nnz asm fact solve total l2 max res
ROW = re.compile(r"^(HSOMS|HHPS)\s+(\d+)\s+(\d+)" + r"\s+(\S+)" * 7)

if args.from_csv is None:
    rows = []
    for k in range(args.kmin, args.kmax + 1):
        delta = 10.0 ** (-k)
        cmd = [sys.executable, TEST, "--p", str(args.p), "--nb", str(args.nb),
               "--kh", repr(k0 + delta), "--p-factor", repr(float(args.p_factor)),
               "--backend", args.backend, "--device", args.device] \
              + (["--expl-inverse"] if args.expl_inverse else [])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(f"\n--- child failed (exit {proc.returncode}): {' '.join(cmd)}\n"
                             f"--- stdout:\n{proc.stdout}\n--- stderr:\n{proc.stderr}\n")
            sys.exit(proc.returncode)
        got = {}
        for line in proc.stdout.splitlines():
            mt = ROW.match(line)
            if mt:
                f = [float(x) for x in mt.groups()[3:]]
                got[mt.group(1)] = f[4]                 # skeleton rel l2
        rows.append((delta, got['HSOMS'], got['HHPS']))
        print(f"delta = 1e-{k}:  HSOMS {got['HSOMS']:.2e}   HHPS {got['HHPS']:.2e}", flush=True)
    np.savetxt(csv, np.array(rows), delimiter=",",
               header=f"k0={k0!r} (m^2+n^2={s_best}), p={args.p}, nb={args.nb}, "
                      f"p_factor={args.p_factor}, expl_inverse={args.expl_inverse}\n"
                      "delta,hsoms_skel_l2,hhps_skel_l2")
    print("wrote", csv)

data = np.loadtxt(csv, delimiter=",")
kk = -np.log10(data[:, 0])

C_SOMS, C_HPS = "#257de0", "#f47230"          # categorical slots 1, 2
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for name, col, mk, err in [("HSOMS", C_SOMS, "o", data[:, 1]),
                           ("HHPS", C_HPS, "s", data[:, 2])]:
    ax.semilogy(kk, err, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.2,
                label={"HSOMS": "HSOMS (normalized ND on SOMS)",
                       "HHPS": "HHPS (ND on HPS)"}[name], zorder=3)
    ax.annotate(name, (kk[-1], err[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)
ax.set_xticks(kk)
ax.set_xticklabels([f"$10^{{-{int(round(v))}}}$" for v in kk])
ax.set_xlim(kk[0] - 0.3, kk[-1] + 1.1)
ax.set_xlabel(r"$\delta$  ($\kappa = \pi\sqrt{%d} + \delta$)" % s_best)
ax.set_ylabel("relative $\\ell^2$ error (skeleton)")
ax.set_title(f"2D: approach to the Dirichlet resonance $\\kappa_0 = {k0:.5f}$\n"
             f"unit square, {args.nb}$^2$ boxes, p = {args.p}, nested dissection"
             + (", HSOMS explicit $D^{-1}$" if args.expl_inverse else ""),
             fontsize=10, color=INK)
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.grid(False, which="minor")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="lower right", handlelength=3.2)
fig.tight_layout()
fig.savefig(png, dpi=200)
print("wrote", png)
