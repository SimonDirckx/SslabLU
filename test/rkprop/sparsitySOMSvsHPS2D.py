"""
2D sparsity patterns of the SOMS and HPS interface systems, as they go into the
MUMPS factorization, and of their LU factors.

    SOMS : Sii          (solver/SOMS/SOMS2D_csr.py, p Gauss-Legendre nodes per edge)
    HPS  : Aii = A_CC   (hpsmultidomain, (p+2)^2 leaves, Chebyshev faces: the p
                         interior Chebyshev nodes per edge)

Both have p unknowns per interior edge, so the same block (edge) structure.

python-mumps does not expose the ordering MUMPS computes nor its factors, so this
script reproduces both the way MUMPS obtains them here:

  ordering : the p DOFs of each edge are grouped into one node (as ICNTL(15) = -p
             does), and the compressed edge graph of A + A^T is ordered by METIS
             nested dissection (PETSc 'metisnd'); each method gets its own ordering;
  factors  : MUMPS factors the symmetrized pattern A + A^T, so the L and U
             patterns are those of eliminating pattern(A + A^T) in that order
             (computed with a pivot-free LU of a diagonally dominant matrix with
             exactly that pattern).  MUMPS's own estimate of the number of entries
             in the factors (INFOG(20), METIS, ICNTL(15) = -p) is printed for
             comparison.

    python test/rkprop/sparsitySOMSvsHPS2D.py [--p 8 --nb 16 --kh 30]
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import mumps
from petsc4py import PETSc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import solver.SOMS.SOMS2D_csr as soms2d
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, default=8)
ap.add_argument("--nb", type=int, default=16)
ap.add_argument("--kh", type=float, default=30.)
ap.add_argument("--markersize", type=float, default=None)
args = ap.parse_args()
p, nb, kh = args.p, args.nb, args.kh
h = 1.0 / nb

# ---------------------------------------------------------------------------
# the two matrices
# ---------------------------------------------------------------------------
Sii, _, _, XY_s, Ii_s, _ = soms2d.SOMS_solver_sparse(
    p, p, nb, nb, 1., 1., coeffs={'c11': 1., 'c22': 1., 'c': kh**2}, ct_pde=True)
X_s = XY_s[Ii_s]

pdo = hps_pdo.PDO_2d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.), c=hps_pdo.const(-kh**2))
H = Domain_Driver(BoxGeometry(torch.tensor([[0., 0.], [1., 1.]])), pdo, kh,
                  np.array([h / 2, h / 2]), p=p + 2, d=2)
H.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)
assert not H.hps.interpolate and list(np.atleast_1d(H.hps.q)) == [p, p], \
    "expected HPS on Chebyshev faces with p nodes per edge"
Aii = H.A_CC.tocsr()
X_h = H.hps.xx_ext[H.hps.I_copy1].numpy()


def edge_ids(X):
    """Edge index of every interface DOF, from its coordinates (vertical edges
    first, then horizontal), so both methods use the same edge numbering."""
    fx, fy = X[:, 0] / h, X[:, 1] / h
    on_v = np.abs(fx - np.round(fx)) < 1e-9
    i = np.where(on_v, np.round(fx), np.floor(fx)).astype(int)
    j = np.where(on_v, np.floor(fy), np.round(fy)).astype(int)
    return np.where(on_v, i * nb + j, (nb + 1) * nb + i * (nb + 1) + j)


def block_graph(A, eid):
    """Compressed (edge-level) pattern of A + A^T: one vertex per edge."""
    uid, blk = np.unique(eid, return_inverse=True)
    K = sp.csr_matrix((np.ones(len(blk)), (np.arange(len(blk)), blk)), shape=(len(blk), len(uid)))
    P = (abs(A) + abs(A).T).tocsr()
    P.data[:] = 1.0
    G = (K.T @ P @ K).tocsr()
    G.data[:] = 1.0
    return G, blk, uid


def metis_order(A, eid):
    """MUMPS-like ordering: METIS nested dissection on the compressed edge graph,
    expanded to the DOFs (each edge's DOFs kept together, in their own order)."""
    G, blk, uid = block_graph(A, eid)
    M = PETSc.Mat().createAIJ(G.shape, csr=(G.indptr.astype(PETSc.IntType),
                                            G.indices.astype(PETSc.IntType), G.data))
    rperm = M.getOrdering('metisnd')[0].getIndices()          # new position -> block
    rank = np.empty(len(rperm), dtype=np.int64)
    rank[rperm] = np.arange(len(rperm))                        # block -> new position
    perm = np.lexsort((np.arange(len(blk)), rank[blk]))        # DOFs, by block rank
    return perm, G, uid


def factor_pattern(A, perm):
    """Patterns of L and U for eliminating pattern(A + A^T) in the order perm
    (no pivoting): pivot-free LU of a diagonally dominant matrix with that pattern."""
    P = (abs(A) + abs(A).T).tocsr()
    P.data[:] = 1.0
    P = P[perm][:, perm]
    B = (P + sp.diags(np.asarray(P.sum(axis=1)).ravel() + 1.0)).tocsc()
    lu = spla.splu(B, permc_spec='NATURAL', diag_pivot_thresh=0.0,
                   options=dict(SymmetricMode=True))
    return lu.L.tocsr(), lu.U.tocsr()


def mumps_estimate(A):
    ctx = mumps.Context()
    ctx.set_matrix(A.tocsr(), symmetric=False)
    ctx.mumps_instance.icntl[15] = -p
    ctx.analyze(ordering="metis")
    return int(ctx.mumps_instance.infog[20])


data = {}
for name, A, X in (("SOMS", Sii, X_s), ("HPS", Aii, X_h)):
    eid = edge_ids(X)
    perm, G, uid = metis_order(A, eid)
    L, U = factor_pattern(A, perm)
    data[name] = dict(A=A, Aperm=A[perm][:, perm], L=L, U=U, G=G, uid=uid,
                      nnzLU=L.nnz + U.nnz - A.shape[0], mumps=mumps_estimate(A))

# the edge-level graphs of the two methods (same edge numbering by coordinates)
same_blocks = (np.array_equal(data["SOMS"]["uid"], data["HPS"]["uid"])
               and (data["SOMS"]["G"] != data["HPS"]["G"]).nnz == 0)

print(f"2D, {nb}x{nb} boxes, p = {p}:  n = {Sii.shape[0]} (SOMS), {Aii.shape[0]} (HPS); "
      f"{len(data['SOMS']['uid'])} interior edges")
print(f"edge-level pattern of A + A^T identical for SOMS and HPS: {same_blocks}")
print(f"{'':6s}{'nnz(A)':>10s}{'nnz(L+U) (this ordering)':>27s}{'MUMPS INFOG(20)':>18s}")
for name, d in data.items():
    print(f"{name:6s}{d['A'].nnz:10d}{d['nnzLU']:27d}{d['mumps']:18d}")

# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
C = {"SOMS": "#257de0", "HPS": "#f47230"}                  # categorical slots 1, 2
INK = "#1a1a1a"
ms = args.markersize if args.markersize is not None else max(0.02, 30.0 / Sii.shape[0])
fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
for r, (name, d) in enumerate(data.items()):
    LU = (d["L"] + d["U"]).tocsr()
    panels = [(d["A"], f"{name}: matrix as passed to MUMPS\nnnz = {d['A'].nnz:,}"),
              (d["Aperm"], f"{name}: after nested-dissection ordering\n(METIS on the edge graph)"),
              (LU, f"{name}: L + U\nnnz = {d['nnzLU']:,}  (MUMPS est. {d['mumps']:,})")]
    for c, (M, title) in enumerate(panels):
        ax = axes[r, c]
        ax.spy(M, markersize=ms, color=C[name], rasterized=True)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.tick_params(labelsize=7, colors="#5c5c5c")
        ax.xaxis.set_ticks_position('bottom')          # keep tick labels clear of the titles
fig.suptitle(f"2D interface systems, {nb}$\\times${nb} boxes, p = {p} "
             f"(SOMS: Gauss faces, HPS: Chebyshev faces; {Sii.shape[0]:,} unknowns each)",
             fontsize=11, color=INK)
fig.tight_layout(h_pad=3.0)
png = os.path.join(HERE, f"sparsity2D_p{p}_nb{nb}.png")
fig.savefig(png, dpi=200)
print("wrote", png)
