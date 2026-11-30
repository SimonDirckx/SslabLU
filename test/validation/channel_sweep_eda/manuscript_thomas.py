"""Thomas + Woodbury vs red-black on the cyclic channel (manuscript Sec. 7.2
"Cost", closing Sec. 4.6-4.7 on a real cyclic system). Pairs every finished
thomas run (central_ridge_runs/run_thomas_novtx.sh) with the dense rb run of the
same (p, N, npan_x, npan_y) from the fig 4/5 reruns, and writes into
SSLABLU_EDA_OUT/manuscript_figs/ (default channel_sweep_eda_out/merged_novtx/):

  tab_thomas_rb.csv   every pair: factor time (Thomas split into block-Thomas
                      factor + SMW build), mean per-step interface solve, the
                      paired same-process timings from the thomas run, the
                      one-rhs solver check, and the 800-step field agreement
                      (rel. L2 of eta, u, v at 320^2) between the two runs
  tab_thomas_rb.tex   two rows (Thomas + Woodbury, red-black), factor [s] and
                      solve [ms] per N, at p = SSLABLU_THOMAS_P (default 16)

Timings in the .tex: SSLABLU_THOMAS_TIMING=run (default) uses each run's own
numbers (factor from its log, solve = mean t_solve over its 800 steps), as the
rest of the Sec. 7.2 cost table does; =paired uses the thomas run's
same-process medians for both rows (5 solves after a warm-up, one rb factor),
which removes day-to-day machine-load differences between the two sweeps.

Paths: SSLABLU_MS_THOMAS (default central_ridge_runs/thomas_merged_novtx),
SSLABLU_MS_RB (default central_ridge_runs/solver_merged_novtx), relative to the
repo root. Partial sweeps are fine: whatever finished is used.
"""
import os
import re
import glob
import numpy as np
from eda_common import REPO, MS_OUT as OUT

TH_ROOT = os.path.join(REPO, os.environ.get("SSLABLU_MS_THOMAS", "central_ridge_runs/thomas_merged_novtx"))
RB_ROOT = os.path.join(REPO, os.environ.get("SSLABLU_MS_RB", "central_ridge_runs/solver_merged_novtx"))
P_TEX = int(os.environ.get("SSLABLU_THOMAS_P", "16"))
TIMING = os.environ.get("SSLABLU_THOMAS_TIMING", "run")
FIGS = os.path.join(OUT, "manuscript_figs")
os.makedirs(FIGS, exist_ok=True)
FLOAT = r"([-+\d.eE]+)"


def parse(log, root):
    """Timings and the run directory from one log; None if the run is unfinished."""
    txt = open(log, errors="replace").read()
    m = re.search(r"^output directory\s*=\s*(\S+)", txt, re.M)
    if not m or not os.path.exists(os.path.join(root, m.group(1), "channel_timestep_ssh.npz")):
        return None
    d = os.path.join(root, m.group(1))
    r = dict(dir=d)
    m = re.search(r"\[divergence form\]\s+assemble/factor/keep-slabs = %s / %s / %s" % ((FLOAT,) * 3), txt)
    r["asm"], r["fac"], r["keep"] = (float(x) for x in m.groups())
    m = re.search(r"\[divergence form\]\s+(.+?), one random-rhs solve: rel\. diff = %s" % FLOAT, txt)
    r["check_label"], r["check"] = (m.group(1), float(m.group(2))) if m else ("", np.nan)
    m = re.search(r"thomas factor / smw build = %s / %s s" % (FLOAT, FLOAT), txt)
    r["fac_thomas"], r["fac_smw"] = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    m = re.search(r"paired rb factor = %s s" % FLOAT, txt)
    r["pair_fac_rb"] = float(m.group(1)) if m else np.nan
    m = re.search(r"paired solve medians: .*? = %s / %s / %s / %s s" % ((FLOAT,) * 4), txt)
    r["pair_slv_th"], r["pair_slv_sweep"], r["pair_slv_smw"], r["pair_slv_rb"] = \
        (float(x) for x in m.groups()) if m else (np.nan,) * 4
    C = np.genfromtxt(os.path.join(d, "channel_timestep_diag.csv"), delimiter=",", names=True)
    r["solve"], r["rhs"], r["recon"] = C["t_solve"].mean(), C["t_rhs"].mean(), C["t_recon"].mean()
    return r


def field_diff(d1, d2):
    """max over eta, u, v of the rel. L2 difference of the final 320^2 fields."""
    A, B = np.load(os.path.join(d1, "channel_timestep_ssh.npz")), np.load(os.path.join(d2, "channel_timestep_ssh.npz"))
    return max(np.linalg.norm(A[f] - B[f]) / np.linalg.norm(B[f])
               for f in ("eta_final_320", "u_final_320", "v_final_320"))


rows = []
for log in sorted(glob.glob(os.path.join(TH_ROOT, "logs", "p*_N*_pan*x*_thomas.log"))):
    p, N, npx, npy = (int(x) for x in re.search(r"p(\d+)_N(\d+)_pan(\d+)x(\d+)_thomas", log).groups())
    th = parse(log, TH_ROOT)
    rb_log = os.path.join(RB_ROOT, "logs", "p%d_N%d_pan%dx%d_rb.log" % (p, N, npx, npy))
    rb = parse(rb_log, RB_ROOT) if os.path.exists(rb_log) else None
    if th is None or rb is None:
        print("skip p=%d N=%d pan=%dx%d: %s unfinished or missing"
              % (p, N, npx, npy, "thomas" if th is None else "rb"))
        continue
    nc = npy * p
    rows.append(dict(p=p, N=N, npx=npx, npy=npy, nc=nc, Ntot=N * nc,
                     fac_th=th["fac"], fac_th_thomas=th["fac_thomas"], fac_th_smw=th["fac_smw"],
                     fac_rb=rb["fac"], slv_th=th["solve"], slv_rb=rb["solve"],
                     pair_fac_rb=th["pair_fac_rb"], pair_slv_th=th["pair_slv_th"],
                     pair_slv_sweep=th["pair_slv_sweep"], pair_slv_smw=th["pair_slv_smw"],
                     pair_slv_rb=th["pair_slv_rb"], check=th["check"],
                     field_diff=field_diff(th["dir"], rb["dir"]),
                     step_rb=rb["rhs"] + rb["solve"] + rb["recon"]))

rows.sort(key=lambda r: (r["p"], r["N"]))
if not rows:
    raise SystemExit("no finished thomas/rb pairs under %s and %s" % (TH_ROOT, RB_ROOT))

cols = list(rows[0])
csv = os.path.join(FIGS, "tab_thomas_rb.csv")
np.savetxt(csv, np.array([[r[c] for c in cols] for r in rows], dtype=float),
           delimiter=",", header=",".join(cols), comments="", fmt="%.6g")

print("=============SUMMARY  Thomas + Woodbury vs red-black (dense, cyclic)=============")
print("   p    N   nc     Ntot | factor [s]: thomas (= block + smw)      rb  paired-rb | "
      "solve [ms]: thomas     rb | paired: th sweep smw  rb [ms] | check     fields")
for r in rows:
    print("  %2d  %3d  %4d  %7d |   %7.2f (= %6.2f + %6.2f)  %7.2f  %8.2f | %10.2f %7.2f | "
          "%6.2f %6.2f %5.2f %6.2f | %.1e  %.1e"
          % (r["p"], r["N"], r["nc"], r["Ntot"], r["fac_th"], r["fac_th_thomas"], r["fac_th_smw"],
             r["fac_rb"], r["pair_fac_rb"], 1e3 * r["slv_th"], 1e3 * r["slv_rb"],
             1e3 * r["pair_slv_th"], 1e3 * r["pair_slv_sweep"], 1e3 * r["pair_slv_smw"],
             1e3 * r["pair_slv_rb"], r["check"], r["field_diff"]))
print("ratios thomas/rb (run timings): factor %s, solve %s"
      % (", ".join("N%d %.2f" % (r["N"], r["fac_th"] / r["fac_rb"]) for r in rows if r["p"] == P_TEX),
         ", ".join("N%d %.2f" % (r["N"], r["slv_th"] / r["slv_rb"]) for r in rows if r["p"] == P_TEX)))
print("=================================================================================")

# ---- two-row LaTeX table at p = P_TEX -----------------------------------------------
T = sorted((r for r in rows if r["p"] == P_TEX), key=lambda r: r["N"])
if not T:
    raise SystemExit("no finished pairs at p = %d (SSLABLU_THOMAS_P); csv written to %s" % (P_TEX, csv))
if TIMING == "paired":
    th = [(r["fac_th"], r["pair_slv_th"]) for r in T]
    rb = [(r["pair_fac_rb"], r["pair_slv_rb"]) for r in T]
else:
    th = [(r["fac_th"], r["slv_th"]) for r in T]
    rb = [(r["fac_rb"], r["slv_rb"]) for r in T]
head = " & ".join(r"\multicolumn{2}{c}{$N = %d$}" % r["N"] for r in T)
sub = " & ".join(["factor & solve"] * len(T))
line = lambda name, v: name + " & " + " & ".join("%.2f & %.1f" % (f, 1e3 * s) for f, s in v) + r" \\"
tex = "\n".join([
    r"\begin{tabular}{l" + "rr" * len(T) + "}",
    r"\toprule",
    r" & " + head + r" \\",
    r" & " + sub + r" \\",
    r"\midrule",
    line("Thomas + Woodbury", th),
    line("red-black", rb),
    r"\bottomrule",
    r"\end{tabular}",
    "% p = {}, npan_y = {}, interface size nc = {}; factor [s], solve [ms] per step;"
    " timings: {}".format(P_TEX, T[0]["npy"], T[0]["nc"], TIMING),
])
open(os.path.join(FIGS, "tab_thomas_rb.tex"), "w").write(tex + "\n")
print(tex)
print("wrote", csv, "and tab_thomas_rb.tex")
