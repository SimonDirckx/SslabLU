"""
High-frequency 2D Helmholtz: SOMS (overlapping) vs HPS (non-overlapping), both
solved directly with MUMPS.

    (Delta + kappa^2) u = 0   on [0,1]^2,     u = g on the boundary,

with exact solution u = sum_j w_j Y0(kappa |x - x_j|), a sum of 2D Helmholtz
Green's functions (real part of (i/4) H0^(1), up to a constant) with sources x_j
placed randomly outside the square and random weights w_j ~ U(-1, 1).

Both discretizations use the same physical set-up: nb x nb boxes / leaves and p
interface nodes per box edge: SOMS uses p Gauss-Legendre nodes, HPS its p
interior Chebyshev nodes of the (p + 2)-point leaf grid (the same Chebyshev grid
as the short direction of a SOMS domino).  The skeleton DOF counts match, the
points differ: skeleton errors are measured on each method's own nodes, volume
errors on the same (p + 2)^2 Chebyshev grids of every box.

    SOMS : Sii u_i = -Sib g                    (solver/SOMS/SOMS2D_csr.py)
    HPS  : Aii u_i = -Aix g                    (hpsmultidomain, torch leaf DtNs,
                                                Chebyshev interfaces, leaf
                                                Chebyshev order p + 2; no JAX)

Both sparse systems are factored here with the same python-mumps context.

Run from anywhere:  python test/rkprop/helmholtzSOMSvsHPS.py [--kh 150 --p 10 --nb 32]
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import scipy.special as special
import mumps

import solver.SOMS.SOMS2D_csr as soms2d
import torch
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)


parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
parser.add_argument("--kh", type=float, default=150.)
parser.add_argument("--p", type=int, default=10, help="Gauss-Legendre nodes per box edge")
parser.add_argument("--nb", type=int, default=32, help="boxes per side")
parser.add_argument("--nsrc", type=int, default=10, help="number of exterior sources")
parser.add_argument("--rmin", type=float, default=1.0,
                    help="min source distance to the square's centre")
parser.add_argument("--rmax", type=float, default=1.5,
                    help="max source distance to the square's centre")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--mumps-block", type=int, default=None,
                    help="MUMPS ICNTL(15) block size for the analysis (default p; 0 = off)")
parser.add_argument("--variable", action="store_true",
                    help="SOMS in variable-coefficient mode (ct_pde=False, coefficients "
                         "as callables): same PDE, but one local map per edge, i.e. the "
                         "cost of a genuinely variable-coefficient problem.  HPS always "
                         "builds one DtN per leaf from pointwise coefficients.")
parser.add_argument("--vc", action="store_true",
                    help="variable-coefficient Helmholtz: Delta u + kh^2 (1 + 0.1 rho(x)) u = 0 "
                         "with rho a smooth random field; implies --variable for SOMS.  The "
                         "Green's sum is then only the boundary data (no exact solution); "
                         "accuracy is reported as the SOMS-HPS difference.")
parser.add_argument("--unweighted", action="store_true",
                    help="SOMS with the unweighted merged-direction fit")
args = parser.parse_args()
if args.vc:
    args.variable = True

kh, p, nb = args.kh, args.p, args.nb
mblock = p if args.mumps_block is None else args.mumps_block

# smooth random field rho in [-1, 1]: a few random low-frequency Fourier modes
_rng_c = np.random.default_rng(args.seed + 1)
_nmode = 6
_kvec = _rng_c.integers(-3, 4, size=(_nmode, 2))
_amp = _rng_c.uniform(-1, 1, _nmode)
_amp /= np.abs(_amp).sum()
_phs = _rng_c.uniform(0, 2 * np.pi, _nmode)


def rho_np(x, y):
    r = np.zeros_like(x)
    for (k1, k2), a, ph in zip(_kvec, _amp, _phs):
        r = r + a * np.cos(2 * np.pi * (k1 * x + k2 * y) + ph)
    return r


def rho_torch(xx):
    r = torch.zeros(xx.shape[0], dtype=xx.dtype, device=xx.device)
    for (k1, k2), a, ph in zip(_kvec, _amp, _phs):
        r = r + float(a) * torch.cos(2 * np.pi * (float(k1) * xx[:, 0] + float(k2) * xx[:, 1]) + float(ph))
    return r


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
    d = np.maximum(np.maximum(-s, s - 1), 0)
    return np.linalg.norm(d)


# ---------------------------------------------------------------------------
# MUMPS helpers (python-mumps)
# ---------------------------------------------------------------------------
def mumps_factor(A, block=None):
    """Analyze + factor A.  block > 0 sets ICNTL(15) = -block: MUMPS compresses
    the graph in consecutive blocks of that many unknowns before ordering.
    Both systems are ordered edge by edge with p unknowns per edge, so
    block = p groups each edge into one node (HPS's dense edge rows are
    compressed this way anyway; SOMS's identity diagonal blocks are not)."""
    ctx = mumps.Context()
    ctx.set_matrix(A.tocsr(), symmetric=False)
    if block:
        ctx.mumps_instance.icntl[15] = -int(block)
    tic = time.time()
    ctx.analyze(ordering="metis")
    t_an = time.time() - tic
    for i in (1, 2, 3, 4):                       # mute MUMPS output
        ctx.mumps_instance.icntl[i] = 0
    tic = time.time()
    ctx.factor(reuse_analysis=True)
    t_fac = time.time() - tic
    return ctx, t_an, t_fac


def mumps_solve(ctx, b):
    tic = time.time()
    x = ctx.solve(b)
    return np.asarray(x).ravel(), time.time() - tic


def errors(u, uex):
    return (np.linalg.norm(u - uex) / np.linalg.norm(uex),
            np.max(np.abs(u - uex)) / np.max(np.abs(uex)))


ppw = p * nb / (kh / (2 * np.pi))
print("=" * 72)
print(f"Helmholtz kh = {kh:g}  (unit square, {kh/(2*np.pi):.1f} wavelengths)")
print(f"{nb} x {nb} boxes, p = {p} Gauss nodes per edge  (~{ppw:.1f} skeleton pts / wavelength)")
print(f"{args.nsrc} sources, distance to square in "
      f"[{min(map(dist_to_square, src)):.2f}, {max(map(dist_to_square, src)):.2f}], "
      f"weights in [{wts.min():.2f}, {wts.max():.2f}]")
print(f"MUMPS: metis ordering, ICNTL(15) block = {mblock if mblock else 'off'}")
print("=" * 72)

results = {}

# ---------------------------------------------------------------------------
# SOMS
# ---------------------------------------------------------------------------
weighted = not args.unweighted
if args.vc:
    one = lambda x, y: np.ones_like(x)
    soms_coeffs = {'c11': one, 'c22': one, 'c': lambda x, y: kh**2 * (1 + 0.1 * rho_np(x, y))}
elif args.variable:
    one = lambda x, y: np.ones_like(x)
    soms_coeffs = {'c11': one, 'c22': one, 'c': lambda x, y: kh**2 * np.ones_like(x)}
else:
    soms_coeffs = {'c11': 1., 'c22': 1., 'c': kh**2}
tic = time.time()
Sii, Sib, _, XY_s, Ii_s, Ib_s = soms2d.SOMS_solver_sparse(
    p, p, nb, nb, 1., 1., coeffs=soms_coeffs,
    ct_pde=not args.variable, weighted=weighted)
t_build = time.time() - tic
ctx, t_an, t_fac = mumps_factor(Sii, mblock)
rhs = -(Sib @ u_exact(XY_s[Ib_s]))
ui, t_sol = mumps_solve(ctx, rhs)
results['SOMS'] = dict(n=Sii.shape[0], nnz=Sii.nnz, build=t_build, analysis=t_an,
                       factor=t_fac, solve=t_sol, err=errors(ui, u_exact(XY_s[Ii_s])))
print(f"SOMS ({'weighted' if weighted else 'unweighted'} fit, "
      f"{'variable-coefficient path' if args.variable else 'constant-coefficient path'}) done")
del ctx

# volume: box Dirichlet solves on (p+2)^2 Chebyshev grids from the skeleton values
u_all = np.zeros(XY_s.shape[0]); u_all[Ii_s] = ui; u_all[Ib_s] = u_exact(XY_s[Ib_s])
tic = time.time()
XV_s, UV_s = soms2d.box_solutions(p, p, nb, nb, u_all, 1., 1., coeffs=soms_coeffs)
results['SOMS']['t_vol'] = time.time() - tic
results['SOMS']['err_vol'] = errors(UV_s, u_exact(XV_s))

# ---------------------------------------------------------------------------
# HPS (non-overlapping): hpsmultidomain with Chebyshev interfaces (no mixed term
# -> interpolate=False): the p interior nodes of the (p + 2)-point leaf grid per
# edge, corners dropped; leaf Chebyshev order p + 2.  Leaf DtNs in torch, global
# assembly in scipy; the factorization is done below with MUMPS.
# ---------------------------------------------------------------------------
if args.vc:
    pdo = hps_pdo.PDO_2d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.),
                         c=lambda xx: -kh**2 * (1 + 0.1 * rho_torch(xx)))
else:
    pdo = hps_pdo.PDO_2d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.),
                         c=hps_pdo.const(-kh**2))
tic = time.time()
H = Domain_Driver(BoxGeometry(torch.tensor([[0., 0.], [1., 1.]])), pdo, kh,
                  np.array([0.5 / nb, 0.5 / nb]), p=p + 2, d=2)
H.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)
t_build = time.time() - tic
Aii, Aix = H.A_CC.tocsr(), H.A_CX.tocsr()
XY_hi = H.hps.xx_ext[H.hps.I_copy1].numpy()        # interior unknowns (rows of Aii)
XY_hb = H.XX_active[H.I_Xtot].numpy()              # boundary unknowns (cols of Aix)
ctx, t_an, t_fac = mumps_factor(Aii, mblock)
ui_h, t_sol = mumps_solve(ctx, -(Aix @ u_exact(XY_hb)))
results['HPS'] = dict(n=Aii.shape[0], nnz=Aii.nnz, build=t_build, analysis=t_an,
                      factor=t_fac, solve=t_sol, err=errors(ui_h, u_exact(XY_hi)))
print("HPS done")
del ctx

# volume: HPS leaf solves (its own reconstruction) from the skeleton values
assert np.allclose(H.XX_active[H.I_Ctot].numpy(), XY_hi)
sol_tot = torch.zeros(len(H.hps.I_unique), 1)
sol_tot[H.I_Ctot, 0] = torch.from_numpy(ui_h)
sol_tot[H.I_Xtot, 0] = torch.from_numpy(u_exact(XY_hb))
tic = time.time()
UV_h = H.hps.solve(torch.device('cpu'), sol_tot)[0].numpy().ravel()
results['HPS']['t_vol'] = time.time() - tic
XV_h = H.hps.grid_xx.reshape(-1, 2).numpy()
results['HPS']['err_vol'] = errors(UV_h, u_exact(XV_h))

# same skeleton nodes?  then compare the two solutions directly
same_nodes = XY_s[Ii_s].shape == XY_hi.shape
if same_nodes:
    key = lambda X: np.lexsort((np.round(X[:, 1], 12), np.round(X[:, 0], 12)))
    ks, kh_ = key(XY_s[Ii_s]), key(XY_hi)
    same_nodes = np.allclose(XY_s[Ii_s][ks], XY_hi[kh_], atol=1e-12)

# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
if args.vc:
    for r in results.values():
        r['err'] = r['err_vol'] = (np.nan, np.nan)
    print("\n--vc: kh^2 -> kh^2 (1 + 0.1 rho), |rho| <= 1; no exact solution, errors not reported")
print()
print(f"{'':6s}{'n_i':>8s}{'nnz':>11s}{'build[s]':>10s}{'anal[s]':>9s}"
      f"{'fact[s]':>9s}{'solve[s]':>10s}{'total[s]':>10s}{'rel l2 err':>12s}{'rel max err':>13s}"
      f"{'vol l2 err':>12s}{'vol max err':>13s}{'vol[s]':>8s}")
for name, r in results.items():
    tot = r['build'] + r['analysis'] + r['factor'] + r['solve']
    print(f"{name:6s}{r['n']:8d}{r['nnz']:11d}{r['build']:10.2f}{r['analysis']:9.2f}"
          f"{r['factor']:9.2f}{r['solve']:10.3f}{tot:10.2f}{r['err'][0]:12.2e}{r['err'][1]:13.2e}"
          f"{r['err_vol'][0]:12.2e}{r['err_vol'][1]:13.2e}{r['t_vol']:8.2f}")
print()
print("err: interior skeleton nodes; vol err: all (p+2)^2 Chebyshev nodes of every box "
      "(SOMS: box Dirichlet solves from the skeleton; HPS: its leaf solves); "
      "vol[s] = reconstruction time, not in total")
print(f"skeleton: SOMS {len(Ii_s)} DOFs ({p} Gauss-Legendre per edge), HPS {len(XY_hi)} DOFs "
      f"({p} interior Chebyshev per edge) -> "
      + ("same points" if same_nodes else "different points; skeleton errors on each method's own nodes"))
if same_nodes:
    d = ui[ks] - ui_h[kh_]
    print(f"|u_SOMS - u_HPS| / |u_HPS| on the skeleton = "
          f"{np.linalg.norm(d)/np.linalg.norm(ui_h):.2e}")
