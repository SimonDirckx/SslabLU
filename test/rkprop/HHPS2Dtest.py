"""
HHPS2D (ordinary nested dissection on the 2D HPS skeleton system) vs a direct
sparse solve of the same system, and HSOMS2D on the matching SOMS system.

    (Delta + kh^2) u = 0 on [0,1]^2, u = g on the boundary, exact solution a
    plane wave.  HPS as in helmholtzSOMSvsHPS.py: hpsmultidomain, nb x nb
    leaves, p Gauss-Legendre nodes per leaf edge (c12 = 0; leaf Chebyshev order
    chosen by gauss_face_driver: p + 1 on jlk9/periodic-2d-case).

Run:  python test/rkprop/HHPS2Dtest.py [--nb 16 --p 8 --kh 20]
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import scipy.sparse.linalg as spla
import torch

from solver.SOMS.HHPS2D_csr import HHPS_from_domain, gauss_face_driver
from solver.SOMS.HSOMS2D_csr import HSOMS_solver
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)

parser = argparse.ArgumentParser()
parser.add_argument("--nb", type=int, default=16)
parser.add_argument("--p", type=int, default=8)
parser.add_argument("--kh", type=float, default=20.)
args = parser.parse_args()
kh, p, nb = args.kh, args.p, args.nb

u_exact = lambda X: np.cos(kh * (0.6 * X[:, 0] + 0.8 * X[:, 1]))
err = lambda u, ue: np.linalg.norm(u - ue) / np.linalg.norm(ue)

# ---- HPS ------------------------------------------------------------------
pdo = hps_pdo.PDO_2d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.), c12=hps_pdo.const(0.),  # c12 = 0: Gauss-Legendre faces
                     c=hps_pdo.const(-kh ** 2))
D, p_hps = gauss_face_driver(
    lambda ph: Domain_Driver(BoxGeometry(torch.tensor([[0., 0.], [1., 1.]])), pdo, kh,
                             np.array([0.5 / nb, 0.5 / nb]), p=ph, d=2), p)
print(f"HPS leaf grid {p_hps}^2, {p} Gauss nodes per edge")
D.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)
Aii, Aix = D.A_CC.tocsr(), D.A_CX.tocsr()
XY_hi = np.asarray(D.XX_active[D.I_Ctot])
XY_hb = np.asarray(D.XX_active[D.I_Xtot])
rhs = -(Aix @ u_exact(XY_hb))

H = HHPS_from_domain(D, nb, nb, dbg=1)
tic = time.time(); u = H.solve(rhs); t_sol = time.time() - tic
tic = time.time(); u_ref = spla.spsolve(Aii.tocsc(), rhs); t_ref = time.time() - tic
ue = u_exact(XY_hi)
print(f"\nHHPS : L = {H.L}, top separator {len(H.top)} DOFs, n = {H.n}, "
      f"build {H.t_build:.2f}s, solve {t_sol:.3f}s;  spsolve {t_ref:.2f}s")
print(f"       rel residual {np.linalg.norm(Aii @ u - rhs) / np.linalg.norm(rhs):.2e}, "
      f"|u - u_spsolve| / |u_spsolve| = {err(u, u_ref):.2e}, "
      f"error vs exact {err(u, ue):.2e} (spsolve {err(u_ref, ue):.2e})")

# ---- SOMS, same leaves / nodes ---------------------------------------------
Hs, Sib, ftild, XY, Ii, Ib = HSOMS_solver(p, p, nb, nb, coeffs={'c11': 1., 'c22': 1., 'c': kh ** 2})
tic = time.time(); us = Hs.solve(-(Sib @ u_exact(XY[Ib]))); t_sol_s = time.time() - tic
print(f"HSOMS: L = {Hs.L}, top separator {len(Hs.top)} DOFs, n = {Hs.n}, "
      f"build {Hs.t_build:.2f}s, solve {t_sol_s:.3f}s, error vs exact {err(us, u_exact(XY[Ii])):.2e}")
print(f"stored entries: HHPS {H.nnz_factors()}, HSOMS {Hs.nnz_factors()}")
