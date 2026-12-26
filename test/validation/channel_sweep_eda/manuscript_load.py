"""Load the two channel sweeps used by the manuscript figures into one table
(pickled to SSLABLU_EDA_OUT/manuscript_rows.pkl, default channel_sweep_eda_out/merged_novtx/). Run from anywhere:
  python test/validation/channel_sweep_eda/manuscript_load.py
  python test/validation/channel_sweep_eda/manuscript_figs.py

Run directories and sweep stdout files, relative to the repo root. Defaults:
the post-merge, vertex-fix-off sweeps (central_ridge_runs/run_compress_novtx.sh)
solver_merged_novtx and rankiso_merged_novtx, under central_ridge_runs/ if they
are there, else at the root, with wall times from the tables that
central_ridge_runs/manuscript_walls_novtx/build_walls.py rebuilds (resumed runs
show 0 s in the sweeps' own SUMMARY tables). Output goes to SSLABLU_EDA_OUT,
default channel_sweep_eda_out/merged_novtx/.
  SSLABLU_MS_SOLVER       solver-preset run directory
  SSLABLU_MS_RANKISO      rankiso-preset run directory
  SSLABLU_MS_SOLVER_OUT   that sweep's tee'd stdout files (SUMMARY wall times):
                          comma-separated paths or glob patterns, merged; a
                          sweep run in several invocations (e.g. one per
                          npan_y) has one file each
  SSLABLU_MS_RANKISO_OUT  likewise for rankiso
  SSLABLU_MS_RANKISO_BIG  optional: rankiso runs on larger layouts (default
                          rankiso_big_novtx, used if it exists; from
                          central_ridge_runs/run_rankiso_big_novtx.sh). Loaded
                          as rankiso rows tagged big=True: they enter fig 8
                          (a, c) but not the reference or the fig 3-7 layouts
  SSLABLU_MS_RANKISO_BIG_OUT  its sweep stdout files (default <that dir>/sweep*.out)
  SSLABLU_MS_RANKISO_BIG_REPS  repeats of those runs (default <that dir>_rep*, each
                          with its own sweep*.out): only their wall times are read,
                          into wall_reps = [first run, repeats...] of the matching
                          row (fig 8c plots the mean ratio and the range)
  SSLABLU_MS_RANKISO_BIG_FIX  reruns after the HBStorch._left_sv_host fix (default
                          rankiso_fixcheck; central_ridge_runs/run_fixcheck.sh).
                          A run there replaces the larger-layout row of the same
                          name, and that row's repeats come only from <that dir>_rep*
                          (pre-fix repeats are dropped: the bug corrupted the
                          p=8 704x352 N=8 HBS-solver runs, see
                          central_ridge_runs/debug_p8x/NOTES_mkl_thread_bug.md).
                          Main-sweep layouts in it are ignored. 'none' turns it off
Every run directory needs a wall time from one of its preset's files.
"""
import glob, os, re, pickle
import numpy as np
from eda_common import REPO, MS_OUT as OUT
os.makedirs(OUT, exist_ok=True)

os.chdir(REPO)
def _default_root(name):
    """name under central_ridge_runs/ if it is there, else at the repo root."""
    return os.path.join("central_ridge_runs", name) if os.path.isdir(os.path.join("central_ridge_runs", name)) else name


ROOTS = {"solver": os.environ.get("SSLABLU_MS_SOLVER", _default_root("solver_merged_novtx")),
         "rankiso": os.environ.get("SSLABLU_MS_RANKISO", _default_root("rankiso_merged_novtx"))}
OUTS = {k: sorted({f for pat in os.environ.get(v, d).split(",") if pat for f in glob.glob(pat.strip())})
        for k, v, d in (("solver", "SSLABLU_MS_SOLVER_OUT", "central_ridge_runs/manuscript_walls_novtx/solver_walls.out"),
                        ("rankiso", "SSLABLU_MS_RANKISO_OUT", "central_ridge_runs/manuscript_walls_novtx/rankiso_walls.out"))}
BIG = os.environ.get("SSLABLU_MS_RANKISO_BIG", _default_root("rankiso_big_novtx"))
BIG_OUTS = sorted({f for pat in os.environ.get("SSLABLU_MS_RANKISO_BIG_OUT", BIG + "/sweep*.out").split(",")
                   if pat for f in glob.glob(pat.strip())})
SOURCES = [(k, ROOTS[k], OUTS[k], False) for k in ROOTS]
if glob.glob(BIG + "/run_sslablu_channel_*_nsteps800_*"):
    SOURCES.append(("rankiso", BIG, BIG_OUTS, True))
for _p in ROOTS.values():
    if not os.path.isdir(_p):
        raise SystemExit("%s not found (see the SSLABLU_MS_* variables)" % _p)
for _k, _v in OUTS.items():
    if not _v:
        raise SystemExit("no sweep stdout file for %s (see the SSLABLU_MS_* variables)" % _k)
ROWS_PKL = os.path.join(OUT, "manuscript_rows.pkl")
FIELDS = [f + "_" + t + "_320" for f in ("eta", "u", "v") for t in ("mid", "final")]


def wall_times(out):
    """{(p, N, npx, npy, solver, RK, RB_RK): seconds} from a sweep's SUMMARY tables
    (every one in the file, later ones winning; a resumed sweep lists the runs it
    found done as 'skipped 0.0', which never replaces a time)."""
    W = {}
    txt = open(out).read()
    # per-run progress lines first ("[i/n] p=8 N=8 pan=128x256 rbhbs RK=12 RB_RK=8: ok in 3738.4 s"):
    # a sweep cut off before its SUMMARY (reboot, kill) has its times only there
    for m in re.finditer(r"^\[\d+/\d+\] p=(\d+) N=(\d+) pan=(\d+)x(\d+) (\S+) RK=(\d+)(?: RB_RK=(\d+))?\S*: ok in ([\d.]+) s", txt, re.M):
        p, N, npx, npy, solver, rk = int(m[1]), int(m[2]), int(m[3]), int(m[4]), m[5], int(m[6])
        rbrk = int(m[7]) if m[7] else (rk if solver == "rbhbs" else 0)
        W[(p, N, npx, npy, solver, rk, rbrk)] = float(m[8])
    for line in "\n".join(txt.split("SUMMARY  (")[1:]).splitlines():
        f = line.split()
        if len(f) in (9, 10) and f[0].isdigit() and f[1].isdigit() and ("ok" in f or "skipped" in f):
            if len(f) == 10:                         # ... solver RK RB_RK status time dir
                npy, p, N, npx, solver, rk, rbrk = int(f[0]), int(f[1]), int(f[2]), int(f[3]), f[4], int(f[5]), f[6]
                rbrk = int(rbrk) if rbrk != "-" else 0
                t = float(f[8])
            else:                                    # ... solver RK=RB_RK status time dir
                npy, p, N, npx, solver = int(f[0]), int(f[1]), int(f[2]), int(f[3]), f[4]
                rk = 0 if f[5] == "-" else int(f[5]); rbrk = rk if solver == "rbhbs" else 0
                t = float(f[7])
            if "skipped" in f:
                W.setdefault((p, N, npx, npy, solver, rk, rbrk), None)
            else:
                W[(p, N, npx, npy, solver, rk, rbrk)] = t
    return W


def merged_walls(outs):
    W = {}
    for _o in outs:
        for k, t in wall_times(_o).items():
            if t is not None or k not in W:
                W[k] = t
    return W


def load_run(d, sweep, big, root, outs, W, logs):
        S = np.load(d + "/channel_timestep_ssh.npz")
        r = dict(sweep=sweep, big=big, root=root, dir=os.path.basename(d),
                 p=int(S["p"]), N=int(S["N"]), npx=int(S["npan_x"]), npy=int(S["npan_y"]),
                 solver=str(S["solver"]), rk=int(S["rk"]), rbrk=int(S["rb_rk"]) if str(S["solver"]) == "rbhbs" else 0,
                 check=float(S["solver_check"]), mean_mid=float(S["eta_mean_mid"]), mean_final=float(S["eta_mean_final"]))
        for f in FIELDS:
            r[f] = S[f].copy()
        C = np.genfromtxt(d + "/channel_timestep_diag.csv", delimiter=",", names=True)
        r["ts"] = {k: C[k].copy() for k in C.dtype.names}
        r.update(t_rhs=C["t_rhs"].mean(), t_solve=C["t_solve"].mean(), t_recon=C["t_recon"].mean())
        tag = ("rb" if r["solver"] == "rb" and r["rk"] == 0 else
               "rb_rk%d" % r["rk"] if r["solver"] == "rb" else
               "rbhbs_rk%d" % r["rk"] if (r["rk"] == r["rbrk"] and sweep == "solver") else
               "rbhbs_rk%d_rbrk%d" % (r["rk"], r["rbrk"]))
        txt = open(logs["p%d_N%d_pan%dx%d_%s.log" % (r["p"], r["N"], r["npx"], r["npy"], tag)]).read()
        m = re.search(r"\[divergence form\]\s+assemble/factor/keep-slabs = ([\d.]+) / ([\d.]+) / ([\d.]+)", txt)
        r["asm"], r["fac"], r["keep"] = (float(x) for x in m.groups())
        r["forms"] = 2 if "[non-conservative]" in txt else 1
        r["setup"] = float(re.search(r"setup \(both forms\)\s+=\s+([\d.]+)", txt).group(1))
        mr = re.search(r"residual \(wall leakage\)=\s+(\S+)\s+\((\S+) rel\)", txt)
        r["mass_abs"], r["mass_rel"] = float(mr.group(1)), float(mr.group(2))
        r["gate"] = {k: float(v) for k, v in re.findall(
            r"(leaf d/dx matrix|leaf d/dy matrix|skeleton body-rhs|reconstruction|wall du/dn vs data) rel\. err\s+=\s+(\S+)", txt)}
        lc = re.findall(r"cached leaf path vs hpsalt, random data: rel\. diff = (\S+)", txt)
        r["leaf_check"] = max(map(float, lc)) if lc else np.nan
        r["wall_v"] = float(re.search(r"final max\|v\| at walls\s+=\s+(\S+)", txt).group(1))
        key = (r["p"], r["N"], r["npx"], r["npy"], r["solver"], r["rk"], r["rbrk"])
        if W.get(key) is None:
            raise SystemExit("%s/%s has no wall time in %s" % (root, r["dir"], outs))
        r["wall"] = W[key]
        return r


rows = []
for sweep, root, outs, big in SOURCES:
    W = merged_walls(outs)
    logs = {os.path.basename(l): l for l in glob.glob(root + "/logs/**/*.log", recursive=True)}
    for d in sorted(glob.glob(root + "/run_sslablu_channel_*_nsteps800_*")):
        rows.append(load_run(d, sweep, big, root, outs, W, logs))
FIX = os.environ.get("SSLABLU_MS_RANKISO_BIG_FIX", _default_root("rankiso_fixcheck"))
FIXED = []
if FIX != "none" and os.path.isdir(FIX):
    _outs = sorted(glob.glob(FIX + "/sweep*.out"))
    _W = merged_walls(_outs)
    _logs = {os.path.basename(l): l for l in glob.glob(FIX + "/logs/**/*.log", recursive=True)}
    for i, r in enumerate(rows):
        d = FIX + "/" + r["dir"]
        if r["big"] and os.path.exists(d + "/channel_timestep_ssh.npz"):
            rows[i] = load_run(d, r["sweep"], True, FIX, _outs, _W, _logs)
            rows[i]["fixed"] = True
            FIXED.append(r["dir"])
REPS = sorted(d for pat in os.environ.get("SSLABLU_MS_RANKISO_BIG_REPS", BIG + "_rep*").split(",") if pat
              for d in glob.glob(pat.strip()) if os.path.isdir(d))
FIX_REPS = sorted(d for d in glob.glob(FIX + "_rep*") if os.path.isdir(d)) if FIXED else []
for r in rows:
    r["wall_reps"] = [r["wall"]]
for _d, _fixed in [(d, False) for d in REPS] + [(d, True) for d in FIX_REPS]:
    W = merged_walls(sorted(glob.glob(_d + "/sweep*.out")))
    for r in rows:
        if r["big"] and r.get("fixed", False) == _fixed:
            t = W.get((r["p"], r["N"], r["npx"], r["npy"], r["solver"], r["rk"], r["rbrk"]))
            done = glob.glob(_d + "/" + r["dir"] + "/channel_timestep_ssh.npz")
            if t is not None and done:
                r["wall_reps"].append(t)
pickle.dump(dict(rows=rows, roots=ROOTS, outs=OUTS, fixed=(FIX, FIXED), big=(BIG, BIG_OUTS) if SOURCES[-1][3] else None), open(ROWS_PKL, "wb"))
print(len(rows), "runs", {s: sum(r["sweep"] == s and not r["big"] for r in rows) for s in ROOTS},
      "+ %d larger rankiso layouts from %s (%d with repeats in %s)" % (sum(r["big"] for r in rows), BIG,
          sum(len(r["wall_reps"]) > 1 for r in rows), REPS) if SOURCES[-1][3] else "",
      "; %d replaced by post-fix reruns in %s" % (len(FIXED), FIX) if FIXED else "",
      "from", OUTS, "->", ROWS_PKL)
