"""
3D: error vs distance to a Dirichlet resonance, SOMS (weighted) vs HPS.

Runs helmholtzSOMSvsHPS3D.py at kh = k0 + delta, k0 = pi*sqrt(l^2+m^2+n^2) the
unit-cube Dirichlet resonance closest to --kh0, for delta = 1e-1 ... 1e-8 (down
to about sqrt(machine eps)), collects the relative l2 skeleton errors, and
writes a CSV and a semilog-y plot next to this script.

SOMS defaults to the HPS-matched domino grid (p + 2)^2 x [sqrt(2) (p + 2)]
(--p-cheb-const 2) with the face-averaged lift (--face-avg); use
--p-cheb-const 0 --no-face-avg for the original SOMS3D set-up, and
--edge-deriv for the joint E^+ lift with edge-derivative rows (implies
--no-face-avg).

    python test/rkprop/plotResonanceSOMSvsHPS3D.py [--p 8 --nb 6 --kh0 30]
    python test/rkprop/plotResonanceSOMSvsHPS3D.py --from-csv resonance3D_p8_nb6_c2_favg.csv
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
TEST = os.path.join(HERE, "helmholtzSOMSvsHPS3D.py")

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=8)
ap.add_argument("--nb", type=int, default=6)
ap.add_argument("--kh0", type=float, default=30.)
ap.add_argument("--p-cheb-const", type=int, default=2)
ap.add_argument("--face-avg", action=argparse.BooleanOptionalAction, default=True,
                help="SOMS face-averaged lift (default on; --no-face-avg = joint E^+)")
ap.add_argument("--edge-deriv", action="store_true",
                help="SOMS joint E^+ lift with Cheb-vs-Gauss edge-normal derivative rows "
                     "(implies --no-face-avg; --p-cheb-const <= 2)")
ap.add_argument("--p-factor", type=float, default=np.sqrt(2.0))
ap.add_argument("--solver", choices=["mumps", "nd"], default="mumps",
                help="direct solver passed to helmholtzSOMSvsHPS3D.py (nd: nb a power of 2)")
ap.add_argument("--expl-inverse", action="store_true",
                help="--solver nd: HSOMS with explicit D^-1")
ap.add_argument("--kmin", type=int, default=1, help="largest delta = 10^-kmin")
ap.add_argument("--kmax", type=int, default=8, help="smallest delta = 10^-kmax")
ap.add_argument("--from-csv", default=None, help="only re-plot an existing CSV")
args = ap.parse_args()
if args.edge_deriv:
    args.face_avg = False

# closest Dirichlet resonance of the unit cube
M = int(args.kh0 / np.pi) + 3
s_best = min((l * l + m * m + n * n for l in range(1, M) for m in range(1, M) for n in range(1, M)),
             key=lambda s: abs(np.pi * np.sqrt(s) - args.kh0))
k0 = float(np.pi * np.sqrt(s_best))
tag = f"p{args.p}_nb{args.nb}" + (f"_c{args.p_cheb_const}" if args.p_cheb_const else "") \
    + ("_favg" if args.face_avg else "") + ("_ed" if args.edge_deriv else "") + ("_nd" if args.solver == 'nd' else "") \
    + ("_inv" if args.solver == 'nd' and args.expl_inverse else "")
csv = args.from_csv or os.path.join(HERE, f"resonance3D_{tag}.csv")
png = os.path.join(HERE, f"resonance3D_{tag}.png")

ROW = re.compile(r"^(SOMS|HPS)\s+(\d+)\s+(\d+)" + r"\s+(\S+)" * 7)

if args.from_csv is None:
    rows = []
    for k in range(args.kmin, args.kmax + 1):
        delta = 10.0 ** (-k)
        cmd = [sys.executable, TEST, "--p", str(args.p), "--nb", str(args.nb),
               "--kh", repr(k0 + delta),
               "--p-cheb-const", str(args.p_cheb_const),
               "--p-factor", repr(float(args.p_factor))] \
            + (["--face-avg"] if args.face_avg else []) \
            + (["--edge-deriv"] if args.edge_deriv else []) + ["--solver", args.solver] \
            + (["--expl-inverse"] if args.expl_inverse else [])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(f"\n--- child failed (exit {proc.returncode}): {' '.join(cmd)}\n"
                             f"--- stdout:\n{proc.stdout}\n--- stderr:\n{proc.stderr}\n")
            sys.exit(proc.returncode)
        out = proc.stdout
        got = {}
        for line in out.splitlines():
            mt = ROW.match(line)
            if mt:
                f = [float(x) for x in mt.groups()[3:]]
                got[mt.group(1)] = f[5]                 # skeleton rel l2
        rows.append((delta, got['SOMS'], got['HPS']))
        print(f"delta = 1e-{k}:  SOMS {got['SOMS']:.2e}   HPS {got['HPS']:.2e}", flush=True)
    np.savetxt(csv, np.array(rows), delimiter=",",
               header=f"k0={k0!r} (l^2+m^2+n^2={s_best}), p={args.p}, nb={args.nb}, "
                      f"p_cheb_const={args.p_cheb_const}, p_factor={args.p_factor}, "
                      f"face_avg={args.face_avg}, edge_deriv={args.edge_deriv}\n"
                      "delta,soms_skel_l2,hps_skel_l2")
    print("wrote", csv)

data = np.loadtxt(csv, delimiter=",")
kk = -np.log10(data[:, 0])

C_SOMS, C_HPS = "#257de0", "#f47230"          # categorical slots 1, 2
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for name, col, mk, err in [("SOMS (weighted)", C_SOMS, "o", data[:, 1]),
                           ("HPS", C_HPS, "s", data[:, 2])]:
    ax.semilogy(kk, err, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.2,
                label=f"{name}, skeleton", zorder=3)
    ax.annotate(name, (kk[-1], err[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)
ax.set_xticks(kk)
ax.set_xticklabels([f"$10^{{-{int(round(v))}}}$" for v in kk])
ax.set_xlim(kk[0] - 0.3, kk[-1] + 1.1)
ax.set_xlabel(r"$\delta$  ($\kappa = \pi\sqrt{%d} + \delta$)" % s_best)
ax.set_ylabel("relative $\\ell^2$ error (skeleton)")
ax.set_title(f"3D: approach to the Dirichlet resonance $\\kappa_0 = {k0:.5f}$\n"
             f"unit cube, {args.nb}$^3$ boxes, p = {args.p};  SOMS: p+{args.p_cheb_const} short"
             + (", face-averaged lift" if args.face_avg else
                (", joint $E^+$ lift + edge derivs" if args.edge_deriv else ", joint $E^+$ lift"))
             + (";  nested dissection" + (", explicit $D^{-1}$" if args.expl_inverse else "")
                if args.solver == 'nd' else ";  MUMPS"),
             fontsize=10, color=INK)
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.grid(False, which="minor")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="lower right", handlelength=3.2)
fig.tight_layout()
fig.savefig(png, dpi=200)
print("wrote", png)
