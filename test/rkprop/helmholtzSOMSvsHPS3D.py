"""
3D Helmholtz: SOMS (overlapping, SOMS3D_csr) vs HPS (non-overlapping,
hpsmultidomain), both solved directly with MUMPS.

    (Delta + kappa^2) u = 0   on [0,1]^3,     u = g on the boundary,

with exact solution u = sum_j w_j cos(kappa |x - x_j|) / |x - x_j| (real part of
the free-space Green's function, up to a constant), sources x_j placed randomly
outside the cube, weights w_j ~ U(-1, 1).

Both use nb^3 boxes / leaves with p x p interface nodes per box face: SOMS uses
Gauss-Legendre nodes, HPS the p x p interior Chebyshev nodes of its (p + 2)^2 leaf
face (edges and corners dropped; the same Chebyshev grid as the short directions
of a SOMS domino with --p-cheb-const 2).  The skeleton DOF counts match, the
points differ, so errors are measured on each method's own skeleton nodes.

    SOMS : Sii u_i = -Sib g      domino grid (p + c)^2 x [p_fac (p + c)], c = --p-cheb-const
    HPS  : Aii u_i = -Aix g      leaf grid (p + 2)^3, Chebyshev faces (interior p x p)

Only skeleton errors are reported (no 3D box reconstruction for SOMS).

    python test/rkprop/helmholtzSOMSvsHPS3D.py [--kh 30 --p 8 --nb 6]
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import mumps
import torch

import solver.SOMS.SOMS3D_csr as soms3d
from solver.SOMS.HSOMS3D_csr import HSOMS3D
from solver.SOMS.HHPS3D_csr import HHPS3D_from_domain
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
parser.add_argument("--kh", type=float, default=30.)
parser.add_argument("--p", type=int, default=8, help="Gauss-Legendre nodes per face direction")
parser.add_argument("--nb", type=int, default=6, help="boxes per side")
parser.add_argument("--nsrc", type=int, default=10)
parser.add_argument("--rmin", type=float, default=1.5, help="min source distance to the cube centre")
parser.add_argument("--rmax", type=float, default=2.0, help="max source distance to the cube centre")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--p-cheb-const", type=int, default=0,
                    help="SOMS domino cross-section p + c Chebyshev nodes (default 0)")
parser.add_argument("--p-factor", type=float, default=np.sqrt(2.0),
                    help="SOMS long direction: odd integer nearest p_factor (p + c)")
parser.add_argument("--unweighted", action="store_true", help="SOMS with the unweighted lift")
parser.add_argument("--face-avg", action="store_true",
                    help="SOMS HPS-style lift: each domino face lifted on its own, shared "
                         "edge/corner nodes averaged (needed for --p-cheb-const > 0)")
parser.add_argument("--edge-deriv", action="store_true",
                    help="SOMS joint E^+ lift with Cheb-vs-Gauss in-plane edge-normal derivative "
                         "rows (removes the null space for --p-cheb-const <= 2)")
parser.add_argument("--solver", choices=["mumps", "nd"], default="mumps",
                    help="direct solver for both systems: MUMPS (default) or nested dissection "
                         "(HSOMS3D / HHPS3D; nb must be a power of 2)")
parser.add_argument("--expl-inverse", action="store_true",
                    help="--solver nd: HSOMS applies D^-1 as explicit inverses instead of "
                         "through LU factors")
parser.add_argument("--mumps-block", type=int, default=None,
                    help="MUMPS ICNTL(15) block size (default p^2, one face; 0 = off)")
args = parser.parse_args()

kh, p, nb = args.kh, args.p, args.nb
mblock = p * p if args.mumps_block is None else args.mumps_block
if args.solver == 'nd' and (nb < 2 or nb & (nb - 1)):
    raise SystemExit(f"--solver nd needs nb a power of 2 (got {nb})")

# ---------------------------------------------------------------------------
# exact solution: random exterior Green's sources
# ---------------------------------------------------------------------------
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


def dist_to_cube(s):
    return np.linalg.norm(np.maximum(np.maximum(-s, s - 1), 0))


# ---------------------------------------------------------------------------
# MUMPS (python-mumps), identical for both systems
# ---------------------------------------------------------------------------
def mumps_factor(A, block=None):
    ctx = mumps.Context()
    ctx.set_matrix(A.tocsr(), symmetric=False)
    if block:
        ctx.mumps_instance.icntl[15] = -int(block)
    tic = time.time()
    ctx.analyze(ordering="metis")
    t_an = time.time() - tic
    for i in (1, 2, 3, 4):
        ctx.mumps_instance.icntl[i] = 0
    tic = time.time()
    ctx.factor(reuse_analysis=True)
    return ctx, t_an, time.time() - tic


def mumps_solve(ctx, b):
    tic = time.time()
    x = ctx.solve(b)
    return np.asarray(x).ravel(), time.time() - tic


def errors(u, uex):
    return (np.linalg.norm(u - uex) / np.linalg.norm(uex),
            np.max(np.abs(u - uex)) / np.max(np.abs(uex)))


pc, nl = soms3d.grid_counts(p, args.p_cheb_const, args.p_factor)
print("=" * 72)
print(f"3D Helmholtz kh = {kh:g}  (unit cube, {kh/(2*np.pi):.1f} wavelengths)")
print(f"{nb}^3 boxes, p = {p} Gauss nodes per face direction "
      f"(~{p*nb/(kh/(2*np.pi)):.1f} skeleton pts / wavelength)")
print(f"SOMS domino grid {pc} x {pc} x {nl}, HPS leaf grid {p+2}^3")
print(f"{args.nsrc} sources, distance to cube in "
      f"[{min(map(dist_to_cube, src)):.2f}, {max(map(dist_to_cube, src)):.2f}]")
if args.solver == 'nd':
    print("nested dissection: HSOMS3D (normalized ND" + (", explicit D^-1" if args.expl_inverse else "")
          + ") and HHPS3D (block ND), torch")
else:
    print(f"MUMPS: metis ordering, ICNTL(15) block = {mblock if mblock else 'off'}")
print("=" * 72)

results = {}

# ---------------------------------------------------------------------------
# SOMS
# ---------------------------------------------------------------------------
tic = time.time()
Sii, Sib, _, XY_s, Ii_s, Ib_s = soms3d.SOMS_solver_sparse(
    p, p, p, nb, nb, nb, 1., 1., 1.,
    coeffs={'c11': 1., 'c22': 1., 'c33': 1., 'c': kh**2}, ct_pde=True,
    p_cheb_const=args.p_cheb_const, p_factor=args.p_factor,
    weighted=not args.unweighted, face_avg=args.face_avg, edge_deriv=args.edge_deriv)
t_build = time.time() - tic
lift = soms3d.SOMS_solver_sparse.lift_info[0]
rhs = -(Sib @ u_exact(XY_s[Ib_s]))
if args.solver == 'nd':
    ctx = HSOMS3D(Sii, XY_s[Ii_s], nb, nb, nb, expl_inverse=args.expl_inverse)
    t_an, t_fac = 0., ctx.t_build
    tic = time.time(); ui = ctx.solve(rhs); t_sol = time.time() - tic
else:
    ctx, t_an, t_fac = mumps_factor(Sii, mblock)
    ui, t_sol = mumps_solve(ctx, rhs)
results['SOMS'] = dict(n=Sii.shape[0], nnz=Sii.nnz, build=t_build, analysis=t_an,
                       factor=t_fac, solve=t_sol, err=errors(ui, u_exact(XY_s[Ii_s])))
if args.face_avg:
    print(f"SOMS ({'unweighted' if args.unweighted else 'weighted'} lift, face-averaged) done")
else:
    print(f"SOMS ({'unweighted' if args.unweighted else 'weighted'} lift"
          f"{', edge-deriv' if args.edge_deriv else ''}) done; "
          f"E {lift['shape_E']}, rank {lift['rank']}, nullity {lift['nullity']}")
del ctx

# ---------------------------------------------------------------------------
# HPS (hpsmultidomain, torch leaf DtNs, Chebyshev faces: no mixed term ->
# interpolate=False, the interior p x p nodes of each (p + 2)^2 leaf face)
# ---------------------------------------------------------------------------
pdo = hps_pdo.PDO_3d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.), c33=hps_pdo.const(1.),
                     c=hps_pdo.const(-kh**2))
tic = time.time()
H = Domain_Driver(BoxGeometry(torch.tensor([[0., 0., 0.], [1., 1., 1.]])), pdo, kh,
                  np.array([0.5 / nb] * 3), p=p + 2, d=3)
H.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)
t_build = time.time() - tic
Aii, Aix = H.A_CC.tocsr(), H.A_CX.tocsr()
XY_hi = H.hps.xx_ext[H.hps.I_copy1].numpy()
XY_hb = H.XX_active[H.I_Xtot].numpy()
rhs = -(Aix @ u_exact(XY_hb))
if args.solver == 'nd':
    ctx = HHPS3D_from_domain(H, nb, nb, nb)
    t_an, t_fac = 0., ctx.t_build
    tic = time.time(); ui_h = ctx.solve(rhs); t_sol = time.time() - tic
else:
    ctx, t_an, t_fac = mumps_factor(Aii, mblock)
    ui_h, t_sol = mumps_solve(ctx, rhs)
results['HPS'] = dict(n=Aii.shape[0], nnz=Aii.nnz, build=t_build, analysis=t_an,
                      factor=t_fac, solve=t_sol, err=errors(ui_h, u_exact(XY_hi)))
print("HPS done")
del ctx

key = lambda X: np.lexsort((np.round(X[:, 2], 11), np.round(X[:, 1], 11), np.round(X[:, 0], 11)))
same = XY_s[Ii_s].shape == XY_hi.shape
if same:
    ks, kh_ = key(XY_s[Ii_s]), key(XY_hi)
    same = np.allclose(XY_s[Ii_s][ks], XY_hi[kh_], atol=1e-11)

# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
print()
print(f"{'':6s}{'n_i':>9s}{'nnz':>12s}{'build[s]':>10s}{'anal[s]':>9s}"
      f"{'fact[s]':>9s}{'solve[s]':>10s}{'total[s]':>10s}{'rel l2 err':>12s}{'rel max err':>13s}")
for name, r in results.items():
    tot = r['build'] + r['analysis'] + r['factor'] + r['solve']
    print(f"{name:6s}{r['n']:9d}{r['nnz']:12d}{r['build']:10.2f}{r['analysis']:9.2f}"
          f"{r['factor']:9.2f}{r['solve']:10.3f}{tot:10.2f}{r['err'][0]:12.2e}{r['err'][1]:13.2e}")
print()
print(f"skeleton: SOMS {len(Ii_s)} DOFs ({p}x{p} Gauss-Legendre per face), HPS {len(XY_hi)} DOFs "
      f"({p}x{p} interior Chebyshev per face) -> "
      + ("same points" if same else "different points; errors on each method's own nodes"))
if same:
    print(f"|u_SOMS - u_HPS| / |u_HPS| on the skeleton = "
          f"{np.linalg.norm(ui[ks] - ui_h[kh_]) / np.linalg.norm(ui_h):.2e}")
