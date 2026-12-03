"""
3D nested dissection solvers: HSOMS3D (normalized ND on the SOMS system) and
HHPS3D (block ND on the HPS system, Gauss-Legendre faces), each checked
against the analytical solution.

    (Delta + kh^2) u = 0 on [0,1]^3, u = g on the boundary, exact solution a
    sum of exterior Green's sources (as helmholtzSOMSvsHPS3D.py).

Reported per method: build / solve time, relative residual of the solve (one
sparse mat-vec), relative l2 and max errors on the interior skeleton.  Also
checks that nd_core reproduces the 2D hierarchy of HSOMS2D_csr, and that both
methods use the same faces, the same number of nodes per face, the same
top-level separator and the same skeleton points.

HPS uses Gauss-Legendre faces (c12 = 0); the leaf order is chosen by
HHPS3D_csr.gauss_face_driver so that each face carries p x p Gauss nodes, as
in SOMS (p + 1 on jlk9/periodic-2d-case, p + 2 on older hpsmultidomain).

Factorization backend: torch (block-sparse dense kernels, default; --device
cuda for a GPU) or scipy; --compare-scipy also runs the scipy backend and
checks that both give the same solution.

SOMS local grid as in plotResonanceSOMSvsHPS3D.py: --p-cheb-const c (p + c
nodes across the merge, default 2 = HPS-matched), --p-factor (default sqrt 2),
face-averaged lift (default; --no-face-avg = joint E^+).  The original SOMS3D
set-up is --p-cheb-const 0 --no-face-avg.

Solve-time diagnostics: --threads N (torch + BLAS / OpenMP pools), --gc
on|freeze|off, --repeat-solve R (R timed solves per method, median in the
table); the thread pools of the process are printed at start and before each
method's solves.

Run:  python test/rkprop/HND3Dtest.py [--nb 4 --p 6 --kh 10 --p-cheb-const 2]
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

# --threads must take effect before numpy / scipy / torch create their thread
# pools, so it is read from sys.argv here, ahead of argparse.
_THREADS = None
for _i, _a in enumerate(sys.argv):
    if _a == '--threads' and _i + 1 < len(sys.argv):
        _THREADS = sys.argv[_i + 1]
    elif _a.startswith('--threads='):
        _THREADS = _a.split('=', 1)[1]
if _THREADS is not None:
    for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[_v] = str(_THREADS)

import gc
import numpy as np
import torch
try:
    import threadpoolctl
except ImportError:
    threadpoolctl = None

from solver.SOMS import nd_core
from solver.SOMS.HSOMS3D_csr import HSOMS3D
from solver.SOMS.HHPS3D_csr import HHPS3D_from_domain, gauss_face_driver
from solver.SOMS.SOMS3D_csr import SOMS_solver_sparse, grid_counts
import solver.SOMS.SOMS2D_csr as soms2d
import solver.SOMS.HSOMS2D_csr as hsoms2d
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)

parser = argparse.ArgumentParser()
parser.add_argument("--nb", type=int, default=4, help="boxes per side (power of 2)")
parser.add_argument("--p", type=int, default=6, help="Gauss-Legendre nodes per face direction")
parser.add_argument("--kh", type=float, default=10.)
parser.add_argument("--nsrc", type=int, default=10)
parser.add_argument("--rmin", type=float, default=1.5, help="min source distance to the cube centre")
parser.add_argument("--rmax", type=float, default=2.0, help="max source distance to the cube centre")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dbg", type=int, default=1, help="per-stage statistics (0 = off)")
parser.add_argument("--p-cheb-const", type=int, default=2,
                    help="SOMS domino cross-section p + c Chebyshev nodes (default 2, "
                         "matches an HPS leaf's p + 2; 0 = original SOMS3D grid)")
parser.add_argument("--p-factor", type=float, default=np.sqrt(2.0),
                    help="SOMS long direction: odd integer nearest p_factor (p + c) (default sqrt 2)")
parser.add_argument("--unweighted", action="store_true", help="SOMS with the unweighted lift")
parser.add_argument("--face-avg", action=argparse.BooleanOptionalAction, default=True,
                    help="SOMS face-averaged lift (default on; --no-face-avg = joint E^+ lift, "
                         "rank deficient for --p-cheb-const > 0)")
parser.add_argument("--backend", choices=["torch", "scipy"], default="torch",
                    help="factorization backend (default torch: block-sparse dense kernels)")
parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
parser.add_argument("--profile-solve", action="store_true",
                    help="after the timed solve, solve once more with per-phase / per-stage "
                         "profiling (torch backend)")
parser.add_argument("--value-check", action="store_true",
                    help="report subnormal / zero / non-finite entries of the factors (torch "
                         "backend; with --profile-solve also of the solve vectors)")
parser.add_argument("--flush-denormal", action="store_true",
                    help="torch.set_flush_denormal(True): subnormal numbers are flushed to zero")
parser.add_argument("--threads", type=int, default=None,
                    help="threads for torch and for the BLAS / OpenMP pools of numpy, scipy, "
                         "PETSc (sets OMP/MKL/OPENBLAS_NUM_THREADS before they load; default: "
                         "leave everything as is)")
parser.add_argument("--gc", choices=["on", "freeze", "off"], default="on",
                    help="Python garbage collector during the solves: on (default), freeze "
                         "(gc.freeze() after each factorization) or off (disabled around the solves)")
parser.add_argument("--repeat-solve", type=int, default=1,
                    help="number of timed solves per method; each time is printed and the "
                         "median is reported in the table")
parser.add_argument("--compare-scipy", action="store_true",
                    help="also factor with the scipy backend and report the difference "
                         "(small cases only)")
args = parser.parse_args()
kh, p, nb = args.kh, args.p, args.nb
ok = True
_tp_limit = None
if args.threads is not None:
    torch.set_num_threads(args.threads)
    if threadpoolctl is not None:
        _tp_limit = threadpoolctl.threadpool_limits(limits=args.threads)   # keep the object alive


def thread_report(label):
    """Thread pools of this process: torch, the loaded BLAS / OpenMP libraries
    (threadpoolctl, if installed), the relevant environment variables and the
    kernel's automatic NUMA balancing."""
    print(f"--- threads ({label}) ---")
    print(f"torch: intra-op threads {torch.get_num_threads()}, inter-op threads "
          f"{torch.get_num_interop_threads()}")
    for line in torch.__config__.parallel_info().splitlines():
        if any(k in line for k in ("ATen parallel backend", "OpenMP", "MKL", "Intel")):
            print("  " + line.strip())
    env = {v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                          'OPENBLAS_NUM_THREADS', 'OMP_WAIT_POLICY',
                                          'KMP_BLOCKTIME', 'OMP_PROC_BIND', 'OMP_PLACES')}
    print("env: " + (", ".join(f"{k}={v}" for k, v in env.items() if v is not None) or "(none set)"))
    try:
        with open('/proc/sys/kernel/numa_balancing') as fh:
            print(f"kernel.numa_balancing = {fh.read().strip()}")
    except OSError:
        pass
    if threadpoolctl is None:
        print("threadpoolctl not installed: BLAS / OpenMP pools of numpy and scipy not listed "
              "(pip install threadpoolctl)")
    else:
        for lib in threadpoolctl.threadpool_info():
            print(f"  {lib.get('user_api', '?'):8s} {lib.get('internal_api', '?'):10s} "
                  f"threads {lib.get('num_threads', '?'):>3}  {lib.get('version', '')}  "
                  f"{lib.get('filepath', '')}")
    print("-" * 24, flush=True)

if args.flush_denormal:
    print(f"torch.set_flush_denormal(True): {'enabled' if torch.set_flush_denormal(True) else 'NOT supported on this CPU'}")

print("=" * 72)
print(f"3D Helmholtz kh = {kh:g}, {nb}^3 boxes, p = {p} "
      f"(~{p*nb/(kh/(2*np.pi)):.1f} skeleton pts / wavelength)")
pc_, nl_ = grid_counts(p, args.p_cheb_const, args.p_factor)
print(f"SOMS domino grid {pc_} x {pc_} x {nl_} (over 2 boxes), "
      f"{'face-averaged' if args.face_avg else 'joint E^+'} lift; HPS {p} x {p} Gauss faces (c12 = 0)")
print(f"backend {args.backend}" + (f" on {args.device}" if args.backend == 'torch' else "")
      + (f", torch threads {torch.get_num_threads()}" if args.backend == 'torch' else ""))
print(f"diagnostics: threads {args.threads if args.threads is not None else 'default'}, "
      f"gc {args.gc}, {args.repeat_solve} timed solve(s) per method")
print("=" * 72)
thread_report("start")

# ---- 2D consistency of the shared hierarchy --------------------------------
_, _, _, edges = soms2d.global_dofs(8, 8, 3, 3, 1., 1.)
ied = [e for e in edges if not e[5]]
f2, i2, L2 = hsoms2d.interface_hierarchy(ied, 8, 8)
fg, ig, Lg = nd_core.interface_hierarchy(np.array([e[:3] for e in ied]), (8, 8))
same_ids = all(len(np.unique(np.column_stack([i2[l], ig[l]]), axis=0))
               == len(np.unique(i2[l])) == len(np.unique(ig[l]))      # same partition
               for l in range(1, L2 + 1))
chk = L2 == Lg and np.array_equal(f2, fg) and same_ids
ok &= chk
print(f"nd_core hierarchy == HSOMS2D hierarchy (8 x 8): {'PASS' if chk else 'FAIL'}")

# ---- exact solution: random exterior Green's sources -------------------------
rng = np.random.default_rng(args.seed)
dirs = rng.standard_normal((args.nsrc, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
src = 0.5 + rng.uniform(args.rmin, args.rmax, args.nsrc)[:, None] * dirs
wts = rng.uniform(-1, 1, args.nsrc)


def u_exact(xx):
    u = np.zeros(xx.shape[0])
    for s, w in zip(src, wts):
        r = np.linalg.norm(xx - s, axis=1)
        u += w * np.cos(kh * r) / r
    return u


def errors(u, uex):
    return (np.linalg.norm(u - uex) / np.linalg.norm(uex),
            np.max(np.abs(u - uex)) / np.max(np.abs(uex)))


results = {}


def run(name, H, A, rhs, ue, t_asm, rebuild=None):
    global ok
    thread_report(f"before the {name} solves")   # pools that loaded lazily are listed now
    if args.gc == 'freeze':
        gc.collect()
        gc.freeze()                               # factor objects no longer traversed by gc
    if args.gc == 'off':
        gc.disable()
    times = []
    for _ in range(max(1, args.repeat_solve)):
        tic = time.time(); u_k = H.solve(rhs); times.append(time.time() - tic)
        if len(times) == 1:
            u = u_k
    if args.gc == 'off':
        gc.enable()
    t_sol = float(np.median(times))
    print(f"{name} solve times [s]: " + ", ".join(f"{t:.3f}" for t in times)
          + (f"  (median {t_sol:.3f})" if len(times) > 1 else ""), flush=True)
    res = np.linalg.norm(A @ u - rhs) / np.linalg.norm(rhs)
    ok &= res < 1e-8
    if args.value_check and args.backend == 'torch':
        H.value_report()
    if args.profile_solve and args.backend == 'torch':
        H.solve(rhs, profile=True)
    if args.compare_scipy and args.backend != 'scipy' and rebuild is not None:
        H2 = rebuild('scipy')
        u2 = H2.solve(rhs)
        d = np.linalg.norm(u - u2) / np.linalg.norm(u2)
        ok &= d < 1e-10
        print(f"{name}: |u_{args.backend} - u_scipy| / |u_scipy| = {d:.2e} "
              f"(scipy build {H2.t_build:.2f}s vs {args.backend} {H.t_build:.2f}s)", flush=True)
        del H2
    results[name] = dict(n=H.n, top=len(H.top), nnz=H.nnz_factors(), asm=t_asm,
                         fac=H.t_build, sol=t_sol, res=res, err=errors(u, ue))
    print(f"{name} done: rel residual {res:.2e}, rel l2 error {results[name]['err'][0]:.2e}",
          flush=True)
    return u


# ---- HSOMS3D ---------------------------------------------------------------
print()
tic = time.time()
Sii, Sib, _, XY, Ii, Ib = SOMS_solver_sparse(p, p, p, nb, nb, nb,
                                             coeffs={'c11': 1., 'c22': 1., 'c33': 1., 'c': kh ** 2},
                                             p_cheb_const=args.p_cheb_const,
                                             p_factor=args.p_factor,
                                             weighted=not args.unweighted,
                                             face_avg=args.face_avg, dbg=args.dbg)
t_asm = time.time() - tic
Hs = HSOMS3D(Sii, XY[Ii], nb, nb, nb, backend=args.backend, device=args.device, dbg=args.dbg)
us = run("HSOMS3D", Hs, Sii, -(Sib @ u_exact(XY[Ib])), u_exact(XY[Ii]), t_asm,
         rebuild=lambda be: HSOMS3D(Sii, XY[Ii], nb, nb, nb, backend=be))
del Hs.stages                                    # free the factors before the HPS run

# ---- HHPS3D ----------------------------------------------------------------
print()
pdo = hps_pdo.PDO_3d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.), c33=hps_pdo.const(1.),
                     c12=hps_pdo.const(0.),  # c12 = 0: Gauss-Legendre faces
                     c=hps_pdo.const(-kh ** 2))
tic = time.time()
D, p_hps = gauss_face_driver(
    lambda ph: Domain_Driver(BoxGeometry(torch.tensor([[0., 0., 0.], [1., 1., 1.]])), pdo, kh,
                             np.array([0.5 / nb] * 3), p=ph, d=3), p)
print(f"HPS leaf grid {p_hps}^3 (order chosen for {p} x {p} Gauss nodes per face)", flush=True)
D.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)   # assembly only
t_asm = time.time() - tic
XY_hi = D.XX_active[D.I_Ctot].numpy()
XY_hb = D.XX_active[D.I_Xtot].numpy()
Hh = HHPS3D_from_domain(D, nb, nb, nb, backend=args.backend, device=args.device, dbg=args.dbg)
uh = run("HHPS3D", Hh, D.A_CC.tocsr(), -(D.A_CX.tocsr() @ u_exact(XY_hb)), u_exact(XY_hi), t_asm,
         rebuild=lambda be: HHPS3D_from_domain(D, nb, nb, nb, backend=be))

# ---- same faces, nodes per face, top separator, points? -----------------------
def face_table(H):
    cnt = np.bincount(H.face_of, minlength=len(H.faces))
    return {tuple(int(v) for v in k): int(c) for k, c in zip(H.faces, cnt)}


fs, fh = face_table(Hs), face_table(Hh)
same_faces = fs.keys() == fh.keys()
same_counts = same_faces and all(fs[k] == fh[k] for k in fs)
top_faces = lambda H: {tuple(int(v) for v in H.faces[f]) for f in np.unique(H.face_of[H.top])}
same_top = top_faces(Hs) == top_faces(Hh)
ok &= bool(same_counts and same_top)
key = lambda X: np.lexsort((np.round(X[:, 2], 11), np.round(X[:, 1], 11), np.round(X[:, 0], 11)))
same = XY[Ii].shape == XY_hi.shape
if same:
    ks, kh_ = key(XY[Ii]), key(XY_hi)
    same = np.allclose(XY[Ii][ks], XY_hi[kh_], atol=1e-11)

# ---- report ----------------------------------------------------------------
print()
print(f"{'':8s}{'n_i':>9s}{'top sep':>9s}{'nnz(fac)':>12s}{'asm[s]':>9s}{'fact[s]':>9s}"
      f"{'solve[s]':>10s}{'rel res':>10s}{'rel l2 err':>12s}{'rel max err':>13s}")
for name, r in results.items():
    print(f"{name:8s}{r['n']:9d}{r['top']:9d}{r['nnz']:12d}{r['asm']:9.2f}{r['fac']:9.2f}"
          f"{r['sol']:10.3f}{r['res']:10.2e}{r['err'][0]:12.2e}{r['err'][1]:13.2e}")
print()
per_face = lambda t: sorted(set(t.values()))
print(f"faces: SOMS {len(fs)}, HPS {len(fh)}, same set: {same_faces};  nodes per face: "
      f"SOMS {per_face(fs)}, HPS {per_face(fh)}, equal: {same_counts}")
print(f"same top-level separator (faces): {same_top};  same skeleton points: {same}")
if same:
    print(f"|u_HSOMS - u_HHPS| / |u_HHPS| on the skeleton = "
          f"{np.linalg.norm(us[ks] - uh[kh_]) / np.linalg.norm(uh):.2e}")
print("\nOVERALL:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
