"""
Error vs distance to a Dirichlet resonance: SOMS (weighted) vs HPS.

Runs helmholtzSOMSvsHPS.py at kh = k0 + delta, k0 = pi*sqrt(m^2+n^2) the unit-
square Dirichlet resonance closest to --kh0, for delta = 1e-1 ... 1e-8 (down to
about sqrt(machine eps); below that other round-off effects are hard to
exclude), collects the relative l2 errors on the skeleton and in the volume, and
writes a CSV and a semilog-y plot next to this script.

    python test/rkprop/plotResonanceSOMSvsHPS.py [--p 12 --nb 32 --kh0 150]
    python test/rkprop/plotResonanceSOMSvsHPS.py --from-csv resonance_p12_nb32.csv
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
TEST = os.path.join(HERE, "helmholtzSOMSvsHPS.py")

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=12)
ap.add_argument("--nb", type=int, default=32)
ap.add_argument("--kh0", type=float, default=150.)
ap.add_argument("--kmin", type=int, default=1, help="largest delta = 10^-kmin")
ap.add_argument("--kmax", type=int, default=8, help="smallest delta = 10^-kmax")
ap.add_argument("--from-csv", default=None, help="only re-plot an existing CSV")
args = ap.parse_args()

# closest Dirichlet resonance of the unit square
M = int(args.kh0 / np.pi) + 3
s_best = min((m * m + n * n for m in range(1, M) for n in range(1, M)),
             key=lambda s: abs(np.pi * np.sqrt(s) - args.kh0))
k0 = float(np.pi * np.sqrt(s_best))
tag = f"p{args.p}_nb{args.nb}"
csv = args.from_csv or os.path.join(HERE, f"resonance_{tag}.csv")
png = os.path.join(HERE, f"resonance_{tag}.png")

ROW = re.compile(r"^(SOMS|HPS)\s+(\d+)\s+(\d+)" + r"\s+(\S+)" * 10)

if args.from_csv is None:
    rows = []
    for k in range(args.kmin, args.kmax + 1):
        delta = 10.0 ** (-k)
        out = subprocess.run([sys.executable, TEST, "--p", str(args.p), "--nb", str(args.nb),
                              "--kh", repr(k0 + delta)],
                             capture_output=True, text=True, check=True).stdout
        got = {}
        for line in out.splitlines():
            mt = ROW.match(line)
            if mt:
                f = [float(x) for x in mt.groups()[3:]]
                # build anal fact solve total  l2 max  vol_l2 vol_max  t_vol
                got[mt.group(1)] = (f[5], f[7])        # skeleton l2, volume l2
        rows.append((delta, *got['SOMS'], *got['HPS']))
        print(f"delta = 1e-{k}:  SOMS {got['SOMS'][0]:.2e} / {got['SOMS'][1]:.2e}   "
              f"HPS {got['HPS'][0]:.2e} / {got['HPS'][1]:.2e}")
    np.savetxt(csv, np.array(rows), delimiter=",",
               header=f"k0={k0!r} (m^2+n^2={s_best}), p={args.p}, nb={args.nb}\n"
                      "delta,soms_skel_l2,soms_vol_l2,hps_skel_l2,hps_vol_l2")
    print("wrote", csv)

data = np.loadtxt(csv, delimiter=",")
delta = data[:, 0]
kk = -np.log10(delta)

# ---------------------------------------------------------------------------
# plot: semilog-y against the exponent k of delta = 10^-k (delta -> 0 to the right)
# ---------------------------------------------------------------------------
C_SOMS, C_HPS = "#257de0", "#f47230"          # categorical slots 1, 2
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, ax = plt.subplots(figsize=(6.2, 4.2))
series = [("SOMS (weighted)", C_SOMS, "o", data[:, 1], data[:, 2]),
          ("HPS", C_HPS, "s", data[:, 3], data[:, 4])]
for name, col, mk, skel, vol in series:
    ax.semilogy(kk, skel, color=col, lw=2, marker=mk, ms=5, mec="white", mew=1.0,
                label=f"{name}, skeleton", zorder=4)
    ax.semilogy(kk, vol, color=col, lw=1.6, ls=(0, (4, 2.5)), marker=mk, ms=9, mfc="none",
                mec=col, mew=1.5, label=f"{name}, volume", zorder=3)
    ax.annotate(name, (kk[-1], skel[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=9)

ax.set_xticks(kk)
ax.set_xticklabels([f"$10^{{-{int(round(v))}}}$" for v in kk])
ax.set_xlim(kk[0] - 0.3, kk[-1] + 1.1)
ax.set_xlabel(r"$\delta$  ($\kappa = \pi\sqrt{%d} + \delta$)" % s_best)
ax.set_ylabel("relative $\\ell^2$ error")
ax.set_title(f"Approach to the Dirichlet resonance $\\kappa_0 = {k0:.5f}$\n"
             f"unit square, {args.nb}$\\times${args.nb} boxes, p = {args.p}",
             fontsize=10, color=INK)
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.grid(False, which="minor")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper left", handlelength=3.2)
fig.tight_layout()
fig.savefig(png, dpi=200)
print("wrote", png)
