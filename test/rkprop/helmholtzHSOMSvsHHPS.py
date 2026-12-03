"""
2D Helmholtz: HSOMS (normalized nested dissection on the SOMS system,
solver/SOMS/HSOMS2D_csr.py) vs HHPS (ordinary nested dissection on the HPS
system, solver/SOMS/HHPS2D_csr.py).

    (Delta + kappa^2) u = 0   on [0,1]^2,     u = g on the boundary,

with exact solution u = sum_j w_j Y0(kappa |x - x_j|), sources x_j placed
randomly outside the square, weights w_j ~ U(-1, 1).

Both use nb x nb boxes / leaves (nb a power of 2) with p Gauss-Legendre nodes
per box edge, so the skeletons coincide and the errors are measured on the
same points.  Both factorizations use the same box hierarchy (x first) and end
with the same top-level separator.

    HSOMS : Sii u_i = -Sib g      SOMS2D_csr, factored by HSOMS2D
    HHPS  : Aii u_i = -Aix g      hpsmultidomain (GL faces via c12 = 0, leaf order
                                  chosen by gauss_face_driver for p GL nodes per
                                  edge: p + 1 on jlk9/periodic-2d-case), factored by
                                  HHPS2D

Only skeleton errors are reported.

    python test/rkprop/helmholtzHSOMSvsHHPS.py [--kh 150 --p 12 --nb 32]
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import scipy.special as special
import torch

import solver.SOMS.SOMS2D_csr as soms2d
from solver.SOMS.HSOMS2D_csr import HSOMS2D
from solver.SOMS.HHPS2D_csr import HHPS_from_domain, gauss_face_driver
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
parser.add_argument("--kh", type=float, default=150.)
parser.add_argument("--p", type=int, default=12, help="Gauss-Legendre nodes per box edge")
parser.add_argument("--nb", type=int, default=32, help="boxes per side (power of 2)")
parser.add_argument("--nsrc", type=int, default=10)
parser.add_argument("--rmin", type=float, default=1.0, help="min source distance to the square's centre")
parser.add_argument("--rmax", type=float, default=1.5, help="max source distance to the square's centre")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--p-factor", type=float, default=np.sqrt(2.0),
                    help="SOMS long direction: odd integer nearest p_factor (p + 2)")
parser.add_argument("--unweighted", action="store_true", help="SOMS with the unweighted lift")
parser.add_argument("--yfirst", action="store_true", help="first split in y instead of x")
parser.add_argument("--backend", choices=["torch", "scipy"], default="torch",
                    help="factorization backend (default torch: block-sparse dense kernels)")
parser.add_argument("--device", default="cpu", help="torch device, e.g. cpu or cuda")
parser.add_argument("--expl-inverse", action="store_true",
                    help="HSOMS applies D^-1 as explicit inverses (matrix products) in the "
                         "factorization and the solve, instead of through LU factors")
args = parser.parse_args()

kh, p, nb = args.kh, args.p, args.nb
xfirst = not args.yfirst

# ---------------------------------------------------------------------------
# exact solution: random exterior Green's sources
# ---------------------------------------------------------------------------
rng = np.random.default_rng(args.seed)
ang = rng.uniform(0, 2 * np.pi, args.nsrc)
rad = rng.uniform(args.rmin, args.rmax, args.nsrc)
src = np.column_stack([0.5 + rad * np.cos(ang), 0.5 + rad * np.sin(ang)])
wts = rng.uniform(-1, 1, args.nsrc)


def u_exact(xx):
    u = np.zeros(xx.shape[0])
    for s, w in zip(src, wts):
        u += w * special.y0(kh * np.linalg.norm(xx - s, axis=1))
    return u


def dist_to_square(s):
    return np.linalg.norm(np.maximum(np.maximum(-s, s - 1), 0))


def errors(u, uex):
    return (np.linalg.norm(u - uex) / np.linalg.norm(uex),
            np.max(np.abs(u - uex)) / np.max(np.abs(uex)))


print("=" * 72)
print(f"2D Helmholtz kh = {kh:g}  (unit square, {kh/(2*np.pi):.1f} wavelengths)")
print(f"{nb} x {nb} boxes, p = {p} Gauss nodes per edge "
      f"(~{p*nb/(kh/(2*np.pi)):.1f} skeleton pts / wavelength)")
print(f"{args.nsrc} sources, distance to square in "
      f"[{min(map(dist_to_square, src)):.2f}, {max(map(dist_to_square, src)):.2f}]")
print(f"nested dissection: {'x' if xfirst else 'y'} first, {2 * int(round(np.log2(nb)))} levels, "
      f"backend {args.backend}" + (f" on {args.device}" if args.backend == 'torch' else "")
      + (", HSOMS with explicit D^-1" if args.expl_inverse else ""))
print("=" * 72)

results = {}

# ---------------------------------------------------------------------------
# HSOMS
# ---------------------------------------------------------------------------
tic = time.time()
Sii, Sib, _, XY_s, Ii_s, Ib_s = soms2d.SOMS_solver_sparse(
    p, p, nb, nb, 1., 1., coeffs={'c11': 1., 'c22': 1., 'c': kh**2}, ct_pde=True,
    weighted=not args.unweighted, p_factor=args.p_factor)
t_asm = time.time() - tic
Hs = HSOMS2D(Sii, nb, nb, p, p, xfirst=xfirst, backend=args.backend, device=args.device,
             expl_inverse=args.expl_inverse)
rhs = -(Sib @ u_exact(XY_s[Ib_s]))
tic = time.time(); ui = Hs.solve(rhs); t_sol = time.time() - tic
results['HSOMS'] = dict(n=Sii.shape[0], nnz=Hs.nnz_factors(), asm=t_asm, factor=Hs.t_build,
                        solve=t_sol, err=errors(ui, u_exact(XY_s[Ii_s])),
                        res=np.linalg.norm(Sii @ ui - rhs) / np.linalg.norm(rhs), top=len(Hs.top))
print(f"HSOMS ({'unweighted' if args.unweighted else 'weighted'} lift) done")

# ---------------------------------------------------------------------------
# HHPS (hpsmultidomain, torch leaf DtNs, Gauss-Legendre faces)
# ---------------------------------------------------------------------------
pdo = hps_pdo.PDO_2d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.),
                     c12=hps_pdo.const(0.),  # c12 = 0: Gauss-Legendre faces (leaf order: gauss_face_driver)
                     c=hps_pdo.const(-kh**2))
tic = time.time()
D, p_hps = gauss_face_driver(
    lambda ph: Domain_Driver(BoxGeometry(torch.tensor([[0., 0.], [1., 1.]])), pdo, kh,
                             np.array([0.5 / nb, 0.5 / nb]), p=ph, d=2), p)
D.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)   # assembly only
t_asm = time.time() - tic
Aii, Aix = D.A_CC.tocsr(), D.A_CX.tocsr()
XY_hi = D.XX_active[D.I_Ctot].numpy()
XY_hb = D.XX_active[D.I_Xtot].numpy()
Hh = HHPS_from_domain(D, nb, nb, xfirst=xfirst, backend=args.backend, device=args.device)
rhs = -(Aix @ u_exact(XY_hb))
tic = time.time(); ui_h = Hh.solve(rhs); t_sol = time.time() - tic
results['HHPS'] = dict(n=Aii.shape[0], nnz=Hh.nnz_factors(), asm=t_asm, factor=Hh.t_build,
                       solve=t_sol, err=errors(ui_h, u_exact(XY_hi)),
                       res=np.linalg.norm(Aii @ ui_h - rhs) / np.linalg.norm(rhs), top=len(Hh.top))
print("HHPS done")

key = lambda X: np.lexsort((np.round(X[:, 1], 12), np.round(X[:, 0], 12)))
same = XY_s[Ii_s].shape == XY_hi.shape
if same:
    ks, kh_ = key(XY_s[Ii_s]), key(XY_hi)
    same = np.allclose(XY_s[Ii_s][ks], XY_hi[kh_], atol=1e-12)

# ---------------------------------------------------------------------------
# report  (row format parsed by plotResonanceHSOMSvsHHPS.py)
# ---------------------------------------------------------------------------
print()
print(f"{'':6s}{'n_i':>9s}{'nnz(fac)':>12s}{'asm[s]':>9s}{'fact[s]':>9s}{'solve[s]':>10s}"
      f"{'total[s]':>10s}{'rel l2 err':>12s}{'rel max err':>13s}{'rel res':>10s}")
for name, r in results.items():
    tot = r['asm'] + r['factor'] + r['solve']
    print(f"{name:6s}{r['n']:9d}{r['nnz']:12d}{r['asm']:9.2f}{r['factor']:9.2f}{r['solve']:10.3f}"
          f"{tot:10.2f}{r['err'][0]:12.2e}{r['err'][1]:13.2e}{r['res']:10.2e}")
print()
print(f"top-level separator: HSOMS {results['HSOMS']['top']}, HHPS {results['HHPS']['top']} DOFs")
print(f"HPS leaf grid {p_hps}^2 with {p} Gauss nodes per edge; SOMS domino grid "
      f"{soms2d.cheb_counts(p, args.p_factor)[0]} x {soms2d.cheb_counts(p, args.p_factor)[1]}")
print(f"errors on the interior skeleton nodes ({'identical for both methods' if same else 'NOT identical'})")
if not same:
    print(f"WARNING: skeleton DOFs differ (SOMS {len(Ii_s)}, HPS {len(XY_hi)}): the two methods "
          "are not discretized on the same nodes")
if same:
    print(f"|u_HSOMS - u_HHPS| / |u_HHPS| on the skeleton = "
          f"{np.linalg.norm(ui[ks] - ui_h[kh_]) / np.linalg.norm(ui_h):.2e}")
