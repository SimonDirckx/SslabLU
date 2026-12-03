"""
HHPS in 2D: multilevel direct solver for the sparse 2D HPS skeleton system by
ordinary (block) nested dissection, with the same box hierarchy as HSOMS2D.

The HPS system (e.g. hpsmultidomain's A_CC, Gauss-Legendre interfaces)

    A u = b,        u = skeleton values on the interior box edges,

couples the unknowns of an edge to the edges of the (one or two) leaves it
borders.  Its unknowns are not in the SOMS ordering, so they are assigned to
box edges from their coordinates (points on a vertical line x = i hx with
y in (j hy, (j+1) hy) belong to vertical edge (i, j), and similarly for
horizontal edges; box corners must not carry unknowns).

Hierarchy (as in HSOMS2D_csr.interface_hierarchy)
    nbx x nby leaves (powers of 2), L levels obtained by splitting alternately
    in x and y (x first by default).  An edge is eliminated at the level at
    which it first lies on a subdomain boundary; level 1 is the top-level
    separator.

Ordinary nested dissection
    For stage k = 1, ..., L (level l = L - k + 1), split the remaining
    unknowns into e (interfaces of level l that first appear at level l) and
    r (the rest).  The eliminated interfaces lie in distinct level-(l-1)
    subdomains, so A_ee is block diagonal with one dense block per interface:

        W     = A_ee^{-1} A_er          (block LU solves)
        A    <- A_rr - A_re W           (Schur complement on the rest)

    Stage L eliminates the top-level separator (r empty): its dense LU is the
    final solve.  Solve: upward y_e = A_ee^{-1} f_e, f_r -= A_re y_e; downward
    u_e = y_e - W u_r.

    Unlike HSOMS2D (normalized ND on the SOMS system, identity diagonals, no
    inverse of A_ee), every stage here inverts the separator blocks.

Usage
    H = HHPS2D(A, XY, nbx, nby, box=(0, 0, 1, 1))
    u = H.solve(b)

    or from a built hpsmultidomain Domain_Driver D:  H = HHPS_from_domain(D, nbx, nby)
"""

import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla

try:
    from .HSOMS2D_csr import interface_hierarchy
except ImportError:              # imported as a top-level module
    from HSOMS2D_csr import interface_hierarchy


def edges_from_points(XY, nbx, nby, box=(0., 0., 1., 1.), tol=1e-8):
    """
    Box edge of each skeleton point.  Returns edge_of (n,) and the edge list
    [(dir, i, j)] (dir 0 = vertical edge at x = i hx, y in [j hy, (j+1) hy];
    dir 1 = horizontal edge at y = j hy, x in [i hx, (i+1) hx]).
    """
    x0, y0, x1, y1 = box
    hx, hy = (x1 - x0) / nbx, (y1 - y0) / nby
    sx = (np.asarray(XY)[:, 0] - x0) / hx
    sy = (np.asarray(XY)[:, 1] - y0) / hy
    on_v = np.abs(sx - np.round(sx)) < tol
    on_h = np.abs(sy - np.round(sy)) < tol
    if np.any(on_v & on_h):
        raise ValueError(f"{np.sum(on_v & on_h)} unknowns at box corners: use Gauss-Legendre "
                         "interfaces (no corner nodes)")
    if np.any(~on_v & ~on_h):
        raise ValueError(f"{np.sum(~on_v & ~on_h)} unknowns not on a box edge: check nbx, nby, box")
    d = np.where(on_v, 0, 1)
    i = np.where(on_v, np.round(sx), np.floor(sx)).astype(np.int64)
    j = np.where(on_v, np.floor(sy), np.round(sy)).astype(np.int64)
    key = np.stack([d, i, j], axis=1)
    uniq, edge_of = np.unique(key, axis=0, return_inverse=True)
    return edge_of.ravel(), [tuple(int(v) for v in k) for k in uniq]


class HHPS2D:
    """
    Block nested dissection of a 2D HPS skeleton system (see module doc).

    A          : sparse interior skeleton matrix (n x n).
    XY         : (n, 2) coordinates of its unknowns (row / column order of A).
    nbx, nby   : number of leaves per direction (powers of 2).
    box        : (x0, y0, x1, y1) of the domain.
    xfirst     : first split in x (as HSOMS2D) or in y.
    dbg        : > 0 prints per-stage statistics and checks that A_ee is block
                 diagonal over the eliminated interfaces.
    backend    : 'torch' (block-sparse dense kernels, nd_torch; default) or
                 'scipy' (the sparse implementation below).
    device     : torch device for backend='torch'.

    After construction:  u = self.solve(b)   (b (n,) or (n, nrhs)).
    """

    def __init__(self, A, XY, nbx, nby, box=(0., 0., 1., 1.), xfirst=True, dbg=0,
                 backend='torch', device='cpu'):
        tic0 = time.time()
        A = sp.csr_matrix(A)
        n = A.shape[0]
        if A.shape != (n, n) or len(XY) != n:
            raise ValueError(f"A has shape {A.shape}, XY has {len(XY)} points")
        self.n = n
        self.dtype = np.result_type(A.dtype, np.float64)
        dof_edge, edges = edges_from_points(XY, nbx, nby, box)
        self.edges = edges
        self.first, self.iface, self.L = interface_hierarchy(edges, nbx, nby, xfirst)
        self.stage_of_dof = self.L - self.first[dof_edge] + 1

        self._impl = None
        if backend == 'torch':                  # block-sparse torch version (nd_torch)
            try:
                from .nd_torch import BlockNDTorch
            except ImportError:
                from nd_torch import BlockNDTorch
            self._impl = BlockNDTorch(A, self.first[dof_edge], self.iface[:, dof_edge], self.L,
                                      device=device, dbg=dbg, name="HHPS2D")
            self.top, self.stages, self.stats = self._impl.top, self._impl.stages, self._impl.stats
            self.t_build = time.time() - tic0
            return
        if backend != 'scipy':
            raise ValueError(f"unknown backend {backend!r}")

        S = A.astype(self.dtype)
        cur_edge = dof_edge.copy()
        cur = np.arange(n)
        self.stages, self.stats = [], []

        for l in range(self.L, 0, -1):          # stage k = L - l + 1; l = 1: top separator
            tic = time.time()
            e_loc = np.where(self.first[cur_edge] == l)[0]
            r_loc = np.where(self.first[cur_edge] < l)[0]
            groups = self.iface[l][cur_edge[e_loc]]
            assert np.all(groups >= 0)
            Aee = S[e_loc][:, e_loc].tocoo()
            if dbg > 0:
                off = groups[Aee.row] != groups[Aee.col]
                if np.any(off) and np.abs(Aee.data[off]).max() > 0:
                    print(f"HHPS2D warning: stage {self.L - l + 1}: A_ee couples different "
                          f"interfaces (max |entry| {np.abs(Aee.data[off]).max():.2e})")
            Aee = Aee.tocsr()
            Aer = S[e_loc][:, r_loc].tocsr()
            Are = S[r_loc][:, e_loc].tocsr()

            order = np.argsort(groups, kind='stable')
            _, starts = np.unique(groups[order], return_index=True)
            blocks, wi, wj, wv = [], [], [], []
            for rows in np.split(order, starts[1:]):
                lu = sla.lu_factor(Aee[rows][:, rows].toarray())
                blocks.append((rows, lu))
                if len(r_loc):
                    sub = Aer[rows]
                    cols = np.unique(sub.indices)
                    if len(cols):
                        X = sla.lu_solve(lu, sub[:, cols].toarray())
                        wi.append(np.repeat(rows, len(cols)))
                        wj.append(np.tile(cols, len(rows)))
                        wv.append(X.ravel())
            if wi:
                W = sp.csr_matrix((np.concatenate(wv), (np.concatenate(wi), np.concatenate(wj))),
                                  shape=(len(e_loc), len(r_loc)))
            else:
                W = sp.csr_matrix((len(e_loc), len(r_loc)), dtype=self.dtype)
            S = (S[r_loc][:, r_loc] - Are @ W).tocsr() if len(r_loc) else None

            self.stages.append(dict(level=l, e_loc=e_loc, r_loc=r_loc, W=W, Are=Are,
                                    blocks=blocks, e=cur[e_loc]))
            cur, cur_edge = cur[r_loc], cur_edge[r_loc]
            st = dict(stage=self.L - l + 1, level=l, n_e=len(e_loc), n_r=len(r_loc),
                      n_blocks=len(blocks), max_block=max(len(b[0]) for b in blocks),
                      nnz=0 if S is None else S.nnz, t=time.time() - tic)
            self.stats.append(st)
            if dbg > 0:
                print(f"HHPS2D stage {st['stage']:2d} (level {l:2d}): eliminated {st['n_e']:7d} "
                      f"in {st['n_blocks']:5d} interfaces (max {st['max_block']:5d}), "
                      f"remaining {st['n_r']:7d}, nnz(Schur) = {st['nnz']:9d}, {st['t']:.2f}s")

        self.top = self.stages[-1]['e']          # the top-level separator
        self.t_build = time.time() - tic0
        if dbg > 0:
            print(f"HHPS2D: top separator {len(self.top)} DOFs, build {self.t_build:.2f}s, "
                  f"stored nnz = {self.nnz_factors()}")

    def nnz_factors(self):
        """Stored entries: W and A_re of every stage + the dense separator blocks."""
        if self._impl is not None:
            return self._impl.nnz_factors()
        return int(sum(s['W'].nnz + s['Are'].nnz + sum(len(r) ** 2 for r, _ in s['blocks'])
                       for s in self.stages))

    def solve(self, b, profile=False):
        """Solve A u = b.  profile: torch backend only.  b: (n,) or (n, nrhs)."""
        if self._impl is not None:
            return self._impl.solve(b, profile=profile)
        b = np.asarray(b)
        vec = b.ndim == 1
        f = b.reshape(self.n, -1).astype(np.result_type(self.dtype, b.dtype), copy=True)
        ys = []
        for st in self.stages:                       # upward
            y = f[st['e_loc']]
            for rows, lu in st['blocks']:
                y[rows] = sla.lu_solve(lu, y[rows])
            ys.append(y)
            f = f[st['r_loc']] - st['Are'] @ y
        u = np.zeros((0, f.shape[1]), dtype=f.dtype)  # nothing left above the top separator
        for st, y in zip(reversed(self.stages), reversed(ys)):   # downward
            v = np.empty((len(st['e_loc']) + len(st['r_loc']), y.shape[1]), dtype=y.dtype)
            v[st['r_loc']] = u
            v[st['e_loc']] = y - st['W'] @ u
            u = v
        return u.ravel() if vec else u


def gauss_face_driver(make_driver, p):
    """
    Build an hpsmultidomain Domain_Driver whose leaves carry p Gauss-Legendre
    nodes per face direction, i.e. the same skeleton nodes as SOMS with p.

    make_driver(p_hps) must construct the Domain_Driver with leaf Chebyshev
    order p_hps and a PDO that sets c12 (= 0), which selects Gauss-Legendre
    faces.  The number of Gauss nodes per face direction depends on the
    hpsmultidomain version: q = p_hps - 1 on jlk9/periodic-2d-case and later,
    q = p_hps - 2 before.  p_hps is chosen so that q = p.

    Returns (D, p_hps).  D is constructed but not built.
    """
    for p_hps in (p + 1, p + 2):
        D = make_driver(p_hps)
        if not getattr(D.hps, 'interpolate', False):
            raise ValueError("Domain_Driver did not select Gauss-Legendre faces: the PDO must set "
                             "c12 (= 0), and boundary_nodes must not be 'chebyshev'")
        q = np.atleast_1d(np.asarray(D.hps.q))
        if np.all(q == p):
            return D, p_hps
    raise RuntimeError(f"no leaf order gives {p} Gauss-Legendre nodes per face direction "
                       f"(last tried p_hps = {p_hps}: q = {q})")


def _check_dirichlet_only(D):
    if getattr(D, 'has_neumann', False):
        raise NotImplementedError("Neumann faces add unknowns to A_CC that XX_active[I_Ctot] does not "
                                  "describe; HHPS supports Dirichlet problems only")


def HHPS_from_domain(D, nbx, nby, xfirst=True, dbg=0, backend='torch', device='cpu'):
    """
    HHPS2D for a built hpsmultidomain Domain_Driver D (2D, Dirichlet, faces
    without corner nodes: Gauss-Legendre via c12 = 0, see gauss_face_driver,
    or drop-corner Chebyshev), e.g.  D.build(sparse_assembly='reduced_cpu', ...).
    Factors D.A_CC; the unknowns are D.XX_active[D.I_Ctot].

    Returns H; the Dirichlet solve is  u_C = H.solve(-D.A_CX @ g(D.XX_active[D.I_Xtot])).
    """
    _check_dirichlet_only(D)
    XY = np.asarray(D.XX_active[D.I_Ctot])
    lo = np.asarray(D.XX_active).min(axis=0)
    hi = np.asarray(D.XX_active).max(axis=0)
    return HHPS2D(D.A_CC, XY, nbx, nby, box=(lo[0], lo[1], hi[0], hi[1]), xfirst=xfirst, dbg=dbg,
                  backend=backend, device=device)
