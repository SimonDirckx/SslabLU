"""
HSOMS2D (normalized nested dissection on the 2D SOMS system) vs a direct
sparse solve of the same system.

    (Delta + kh^2) u = 0 on [0,1]^2, u = g on the boundary, exact solution a
    plane wave.  Checks: identity diagonals at every stage (dbg output), the
    final system on the top separator is I, HSOMS == spsolve, error vs exact.

Run:  python test/rkprop/HSOMS2Dtest.py [--nb 16 --p 8 --kh 20]
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import scipy.sparse.linalg as spla

from solver.SOMS.HSOMS2D_csr import HSOMS_solver

parser = argparse.ArgumentParser()
parser.add_argument("--nb", type=int, default=16)
parser.add_argument("--p", type=int, default=8)
parser.add_argument("--kh", type=float, default=20.)
parser.add_argument("--yfirst", action="store_true")
args = parser.parse_args()

kh, p, nb = args.kh, args.p, args.nb
u_exact = lambda X: np.cos(kh * (0.6 * X[:, 0] + 0.8 * X[:, 1]))

H, Sib, ftild, XY, Ii, Ib = HSOMS_solver(p, p, nb, nb, coeffs={'c11': 1., 'c22': 1., 'c': kh ** 2},
                                         xfirst=not args.yfirst, dbg=1)
rhs = -(Sib @ u_exact(XY[Ib]))
tic = time.time(); u = H.solve(rhs); t_sol = time.time() - tic

from solver.SOMS.SOMS2D_csr import SOMS_solver_sparse
Sii = SOMS_solver_sparse(p, p, nb, nb, coeffs={'c11': 1., 'c22': 1., 'c': kh ** 2})[0]
tic = time.time(); u_ref = spla.spsolve(Sii.tocsc(), rhs); t_ref = time.time() - tic

ue = u_exact(XY[Ii])
print()
print(f"levels L = {H.L}, top separator {len(H.top)} DOFs, n_i = {H.n}")
print(f"HSOMS build {H.t_build:.2f}s, solve {t_sol:.3f}s;  spsolve {t_ref:.2f}s")
print(f"rel residual  |Sii u - b| / |b|      = {np.linalg.norm(Sii @ u - rhs) / np.linalg.norm(rhs):.2e}")
print(f"|u_HSOMS - u_spsolve| / |u_spsolve|  = {np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref):.2e}")
print(f"rel error vs exact (HSOMS / spsolve)  = {np.linalg.norm(u - ue) / np.linalg.norm(ue):.2e} / "
      f"{np.linalg.norm(u_ref - ue) / np.linalg.norm(ue):.2e}")
