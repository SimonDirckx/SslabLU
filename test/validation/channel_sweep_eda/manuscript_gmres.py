"""Direct vs iterative figure and table for the barotropic channel (manuscript
Sec. 7.2), from the GMRES-probe sweeps of channel_ridgectr_sweep.py:

  SSLABLU_SWEEP_TEST=gmres      iteration counts over ell/w (p = 8, npan_y = 64,
                                N = 8..128, dt = 0.125..2 h; GMRES on the
                                assembled S, same operator as matrix-free)
  SSLABLU_SWEEP_TEST=gmrescost  matrix-free timings at p = 16, npan_y = 32, 64

Every probe solves the SAME interface system the direct solver solved that
step, so iteration counts and errors are on identical right-hand sides. Writes
into SSLABLU_EDA_OUT/manuscript_figs/ (default channel_sweep_eda_out/merged_novtx/):

  fig10_direct_vs_iterative.pdf/.png
    (a) GMRES iterations to |b - A x|/|b| <= 1e-10 (cold start, median over the
        probed steps after the first) vs ell/w, unpreconditioned and
        right-preconditioned by HBS red-black at ranks 2, 4, 8; dashed: the
        flat-bottom prediction ln(1e10) ell/w (convergence factor e^{-w/ell})
    (b) per-step interface-solve cost relative to the local slab work (rhs +
        reconstruction): direct (measured), matrix-free GMRES and preconditioned
        matrix-free GMRES (MODELLED: iterations x measured matvec [+ apply])
    (c) the Sec. 6 view: preconditioned iterations against the error of the same
        HBS factorization used as a direct solver
  tab_gmres_cost.csv / .tex   gmrescost runs, measured: direct setup, setup in
        matrix-free matvecs, iterations, per-step times, break-even step count
and prints every number it plots.

Paths: SSLABLU_MS_GMRES, SSLABLU_MS_GMRESCOST (default
<repo>/central_ridge_gmres_gpu_runs, <repo>/central_ridge_gmrescost_gpu_runs).
Partial sweeps are fine: whatever finished is used.
"""
import os
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from eda_common import REPO, MS_OUT as OUT

ROOT_IT = os.environ.get("SSLABLU_MS_GMRES", os.path.join(REPO, "central_ridge_gmres_gpu_runs"))
ROOT_COST = os.environ.get("SSLABLU_MS_GMRESCOST", os.path.join(REPO, "central_ridge_gmrescost_gpu_runs"))
FIG = os.path.join(OUT, "manuscript_figs", "")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
                     "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4.5,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
NM = {8: "o", 16: "s", 32: "^", 64: "D", 128: "v"}          # one marker per N (as manuscript_figs)
VC = {0: "#000000", 2: "#D55E00", 4: "#E69F00", 8: "#0072B2", 16: "#009E73"}   # one color per variant
VLAB = lambda rk: "GMRES" if rk == 0 else "GMRES + HBS rank %d" % rk
TOL = 1e-10


def save(fig, name):
    fig.savefig(FIG + name + ".pdf"); fig.savefig(FIG + name + ".png", dpi=220); plt.close(fig)


def panel(a, s, title):
    a.set_title(r"$\bf{%s}$  %s" % (s, title), loc="left", fontsize=9, pad=6)


def tidy(a):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def load(root):
    """One dict per finished run directory under root."""
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "run_sslablu_channel_*_gmres*"))):
        fj, fc = os.path.join(d, "channel_timestep_gmres_setup.json"), os.path.join(d, "channel_timestep_gmres.csv")
        if not (os.path.exists(fj) and os.path.exists(fc)):
            continue
        r = json.load(open(fj))
        cols = open(fc).readline().strip().split(",")
        g = np.atleast_2d(np.loadtxt(fc, delimiter=",", skiprows=1))
        c = {k: i for i, k in enumerate(cols)}
        # drop the first probed step (start from rest) unless it is the only one
        if len(np.unique(g[:, c["step"]])) > 1:
            g = g[g[:, c["step"]] > g[:, c["step"]].min()]
        kt = c["its_%g" % TOL]
        r["its"], r["err"], r["tg"] = {}, {}, {}
        for rk in [0] + sorted(int(k) for k in r["pc"]):
            for wm in (0, 1):
                s = g[(g[:, c["pc_rank"]] == rk) & (g[:, c["warm"]] == wm)]
                if len(s):
                    it = s[:, kt]
                    # a run that never reached TOL within the cap counts as the cap
                    it = np.where(it < 0, r["maxit"], it)
                    r["its"][(rk, wm)] = float(np.median(it))
                    r["err"][(rk, wm)] = float(s[:, c["err_vs_direct"]].max())
                    r["tg"][(rk, wm)] = float(np.median(s[:, c["t_gmres"]]))
                    r.setdefault("unconv", 0)
                    r["unconv"] += int(np.sum(s[:, kt] < 0))
        r["leaf"] = r["t_rhs"] + r["t_rec"]
        nx = 2 * r["npan_y"]
        r["dof"] = nx * r["npan_y"] * r["p"] ** 2 + r["p"] * nx * (2 * r["npan_y"] + 1)
        r["dir"] = os.path.basename(d)
        runs.append(r)
    return runs


IT, COST = load(ROOT_IT), load(ROOT_COST)
print("iteration runs: %d in %s" % (len(IT), ROOT_IT))
print("cost runs:      %d in %s" % (len(COST), ROOT_COST))
if not IT:
    raise SystemExit("no finished gmres runs yet")
RKS = sorted({int(k) for r in IT for k in r["pc"]})

# ------------------------------------------------------------- numbers, printed
print("")
print("ITERATIONS to %.0e (median over probed steps after the first; cold / warm start)" % TOL)
print("   N   dt[h]   ell/w   pred  " + "  ".join("%13s" % ("none" if k == 0 else "pc%d" % k) for k in [0] + RKS)
      + "   max err vs direct   setup asm+fac / mf matvec")
for r in sorted(IT, key=lambda r: (r["N"], r["dt"])):
    s = "  ".join("%6.1f / %5.1f" % (r["its"].get((k, 0), np.nan), r["its"].get((k, 1), np.nan))
                  for k in [0] + RKS)
    e = max(r["err"].values())
    print("%4d  %6.3f  %6.2f  %5.0f  %s   %9.2E   %6.0f%s"
          % (r["N"], r["dt"] / 3600, r["ell_over_w"], np.log(1 / TOL) * r["ell_over_w"], s, e,
             (r["t_asm"] + r["t_fac"]) / r["t_mv_mf"],
             "   (%d probes hit the cap)" % r["unconv"] if r.get("unconv") else ""))
print("")
print("HBS PRECONDITIONERS (as direct solvers: rel. error on one random rhs)")
print("   N   dt[h]   ell/w  " + "  ".join("   rank %-2d err / its" % k for k in RKS))
for r in sorted(IT, key=lambda r: (r["N"], r["dt"])):
    print("%4d  %6.3f  %6.2f  " % (r["N"], r["dt"] / 3600, r["ell_over_w"]) +
          "  ".join("%11.2E / %5.1f" % (r["pc"][str(k)]["solve_err"], r["its"].get((k, 0), np.nan))
                    for k in RKS))

# ------------------------------------------------------------------- the figure
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.42})
xw = np.array([r["ell_over_w"] for r in IT])
xx = np.geomspace(xw.min() / 1.3, xw.max() * 1.3, 50)

XLAB = r"screening length  $N\Delta t\sqrt{gH_0}/L$"

# (a) iterations vs screening length
a = ax[0]
a.plot(xx, np.log(1 / TOL) * xx, "--", color="#777777", lw=0.9, zorder=1)
a.text(xx[18], np.log(1 / TOL) * xx[18] * 1.35, "flat-bottom\nprediction", color="#777777",
       fontsize=7.5, rotation=0, ha="right")
for N in sorted({r["N"] for r in IT}):
    rs = sorted([r for r in IT if r["N"] == N], key=lambda r: r["ell_over_w"])
    for rk in [0] + RKS:
        ys = [r["its"].get((rk, 0), np.nan) for r in rs]
        a.plot([r["ell_over_w"] for r in rs], ys, "-", color=VC[rk], lw=0.6, alpha=0.6, zorder=2)
        a.plot([r["ell_over_w"] for r in rs], ys, NM[N], color=VC[rk], mfc="white" if rk else VC[rk],
               mew=1.0, ms=3.8, zorder=3, ls="none")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel(XLAB); a.set_ylabel("GMRES iterations to $10^{-10}$")
panel(a, "(a)", "Iterations to converge"); tidy(a)

# (b) per-step interface-solve cost / local slab work
a = ax[1]
for r in IT:
    m = NM[r["N"]]
    a.plot(r["ell_over_w"], r["t_slv"] / r["leaf"], m, color="#777777", mfc="#777777", ms=3.8, ls="none")
    it0 = r["its"].get((0, 0))
    if it0 is not None:
        a.plot(r["ell_over_w"], it0 * r["t_mv_mf"] / r["leaf"], m, color=VC[0], mfc=VC[0], ms=3.8, ls="none")
    for rk in RKS:
        itp = r["its"].get((rk, 0))
        if itp is not None:
            tp = itp * (r["t_mv_mf"] + r["pc"][str(rk)]["t_apply"])
            a.plot(r["ell_over_w"], tp / r["leaf"], m, color=VC[rk], mfc="white", mew=1.0, ms=3.8, ls="none")
a.axhline(1.0, color="#bbbbbb", lw=0.6, zorder=0)
a.text(xw.max(), 0.88, "local slab work", fontsize=7, color="#777777", ha="right", va="top")
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel(XLAB); a.set_ylabel("interface solve / local work, per step")
panel(a, "(b)", "Cost per time step"); tidy(a)

# (c) preconditioned iterations vs the factorization's error as a direct solver
a = ax[2]
for r in IT:
    for rk in RKS:
        itp = r["its"].get((rk, 0))
        if itp is not None:
            a.plot(r["pc"][str(rk)]["solve_err"], itp, NM[r["N"]], color=VC[rk], mfc="white",
                   mew=1.0, ms=3.8, ls="none")
a.axvline(1.0, color="#bbbbbb", lw=0.6, zorder=0)
a.set_xscale("log")
a.set_xlabel("HBS red-black error as a direct solver"); a.set_ylabel("preconditioned GMRES iterations")
panel(a, "(c)", "Effect of preconditioner accuracy"); tidy(a)

hv = [Line2D([], [], color=VC[0], marker="o", ls="none", ms=3.8, label=VLAB(0))] + \
     [Line2D([], [], color=VC[k], marker="o", mfc="white", ls="none", ms=3.8, label=VLAB(k)) for k in RKS] + \
     [Line2D([], [], color="#777777", marker="o", ls="none", ms=3.8, label="direct (red-black)")]
hn = [Line2D([], [], color="#444444", marker=NM[N], mfc="white", ls="none", ms=3.8, label="$N=%d$" % N)
      for N in sorted({r["N"] for r in IT})]
fig.legend(handles=hv + hn, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, handletextpad=0.3,
           columnspacing=1.0)
save(fig, "fig10_direct_vs_iterative")
print("")
print("wrote %sfig10_direct_vs_iterative.pdf/.png" % FIG)

# ------------------------------------------------------------ cost table (mf runs)
if COST:
    CR = sorted({int(k) for r in COST for k in r["pc"]})
    hdr = (["npan_y", "p", "N", "dof", "dt_h", "ell_over_w", "direct_setup_s", "setup_in_mf_matvecs",
            "t_mv_mf_s", "its_none"] + ["its_pc%d" % k for k in CR] +
           ["leaf_s", "direct_solve_s", "gmres_mf_s"] + ["gmres_pc%d_s" % k for k in CR] +
           ["breakeven_steps"])
    tab = []
    for r in sorted(COST, key=lambda r: (r["npan_y"], r["N"], r["dt"])):
        setup = r["t_asm"] + r["t_fac"]
        tg0 = r["tg"].get((0, 0), np.nan)
        tab.append([r["npan_y"], r["p"], r["N"], r["dof"], r["dt"] / 3600, r["ell_over_w"], setup,
                    setup / r["t_mv_mf"], r["t_mv_mf"], r["its"].get((0, 0), np.nan)] +
                   [r["its"].get((k, 0), np.nan) for k in CR] +
                   [r["leaf"], r["t_slv"], tg0] + [r["tg"].get((k, 0), np.nan) for k in CR] +
                   # steps after which direct (setup + solves) beats matrix-free GMRES
                   [setup / max(tg0 - r["t_slv"], 1e-30)])
    tab = np.array(tab, dtype=float)
    np.savetxt(FIG + "tab_gmres_cost.csv", tab, delimiter=",", header=",".join(hdr), comments="", fmt="%.6g")
    print("")
    print("COST (matrix-free GMRES, measured; cold start, to %.0e)" % TOL)
    print(" npy   p    N      DoF   dt[h]  ell/w   setup[s]  =mf mv   its " +
          " ".join("pc%-3d" % k for k in CR) + "  local[s]  direct[s]  gmres[s]  " +
          " ".join("pc%d[s]  " % k for k in CR) + " break-even")
    for t in tab:
        print("%4d %3d %4d %8d  %5.3f %6.2f  %8.2f  %6.0f  %5.0f " % tuple(t[[0, 1, 2, 3, 4, 5, 6, 7, 9]]) +
              " ".join("%5.0f" % v for v in t[10:10 + len(CR)]) +
              "  %8.3f  %9.2E  %8.3f  " % tuple(t[10 + len(CR):13 + len(CR)]) +
              " ".join("%7.3f " % v for v in t[13 + len(CR):13 + 2 * len(CR)]) +
              " %8.1f steps" % t[-1])
    with open(FIG + "tab_gmres_cost.tex", "w") as f:
        f.write("% generated by manuscript_gmres.py\n")
        f.write("\\begin{tabular}{rrrrrrrrr}\n\\hline\n")
        f.write("DoF & $N$ & $\\Delta t$ [s] & screening length & setup [s] & GMRES its & "
                "GMRES [s/step] & direct [s/step] & break-even [steps] \\\\\n\\hline\n")
        for t in tab:
            f.write("%s & %d & %d & %.2f & %.2f & %d & %.3f & %.1e & %.1f \\\\\n"
                    % ("{:,}".format(int(t[3])), t[2], round(t[4] * 3600), t[5], t[6], t[9],
                       t[12 + len(CR)], t[11 + len(CR)], t[-1]))
        f.write("\\hline\n\\end{tabular}\n")
    print("wrote %stab_gmres_cost.csv/.tex" % FIG)
