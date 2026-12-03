"""
HSOMS in 2D: multilevel direct solver for the 2D SOMS system by normalized
nested dissection (domino paper, test/rkprop/domino-4.pdf, Sec. 2-3).

This acts on the SOMS interface system of SOMS2D_csr (overlapping dominoes,
identity diagonal), not on an HPS / DtN system:

    Sii u_i = rhs,      rhs = -Sib u_b + ftild[Ii].

Hierarchy
    nbx x nby boxes, nbx = 2^mx, nby = 2^my, L = mx + my levels.  Level l has
    2^l equal subdomains, obtained by splitting alternately in x and y (x first
    by default, Fig. 2.1); level L = the boxes, level 1 = two halves.  The
    interfaces of level l are the subdomain boundaries of level l, each one
    shared by two neighbouring level-l subdomains (a level-l domino); at level L
    every interior box edge is an interface.  The interfaces eliminated at level
    l are the ones that first appear at level l (Fig. 2.1, orange); the
    remaining ones merge into the interfaces of level l - 1.

Normalized nested dissection (Sec. 3, Prop. 3.1)
    S^(0) = Sii, the level-L equilibrium (identity diagonal per edge).
    For stage k = 1, ..., L - 1 (level l = L - k + 1), split the unknowns of
    S^(k-1) into e (interfaces eliminated at level l) and r (the rest):

        S^(k-1) = [ I     S_er ]        S_ee = I: the diagonal blocks of the
                  [ S_re  S_rr ]        level-l interfaces are identity, and
                                        two eliminated interfaces never share a
                                        domino.
        T       = S_rr - S_re S_er      (Schur complement, no inverse needed)
        D       = blockdiag of T over the level-(l-1) interfaces
        S^(k)   = D^{-1} T              = the level-(l-1) equilibrium (2.5),
                                          identity diagonal again
        f^(k)   = D^{-1} (f_r - S_re f_e)

    After stage L - 1 only the level-1 interface (the top-level separator)
    remains and S^(L-1) = I: the final solve is the last D^{-1}.  Back
    substitution: u_e = f_e - S_er u_r, from the top down.

Usage
    H, Sib, ftild, XY, Ii, Ib = HSOMS_solver(p, p, nb, nb, coeffs=...)
    u_i = H.solve(-Sib @ g + ftild[Ii])

    or, for an already assembled Sii:  H = HSOMS2D(Sii, nbx, nby, px, py)
"""

import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla

try:
    from . import SOMS2D_csr as soms2d
except ImportError:              # imported as a top-level module
    import SOMS2D_csr as soms2d


# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------

def _log2(n, name):
    m = int(round(np.log2(n))) if n >= 1 else -1
    if m < 0 or 2 ** m != n:
        raise ValueError(f"{name} = {n} must be a power of 2")
    return m


def split_schedule(nbx, nby, xfirst=True):
    """Split direction (0 = x, 1 = y) of each level 1..L: alternating,
    starting with x (xfirst) or y, continuing in the remaining direction once
    the other one is exhausted."""
    mx, my = _log2(nbx, 'nbx'), _log2(nby, 'nby')
    seq, cnt, want = [], [0, 0], 0 if xfirst else 1
    while cnt[0] < mx or cnt[1] < my:
        d = want if cnt[want] < (mx, my)[want] else 1 - want
        seq.append(d)
        cnt[d] += 1
        want = 1 - d
    return seq


def interface_hierarchy(edges, nbx, nby, xfirst=True):
    """
    For the interior edges `edges` (list of (dir, i, j, ...) as in
    SOMS2D_csr.global_dofs) return

        first[k]     level at which edge k first lies on a subdomain boundary
                     (= the level at which it is eliminated; 1 = top separator)
        iface[l][k]  id (0..) of the level-l interface containing edge k, or -1
                     if edge k is not on a level-l subdomain boundary
        L            number of levels
    """
    seq = split_schedule(nbx, nby, xfirst)
    L = len(seq)
    D = np.array([e[0] for e in edges])
    I = np.array([e[1] for e in edges])
    J = np.array([e[2] for e in edges])
    first = np.full(len(edges), -1)
    iface = -np.ones((L + 1, len(edges)), dtype=np.int64)
    for l in range(1, L + 1):
        wx = nbx >> sum(1 for d in seq[:l] if d == 0)   # subdomain width in boxes
        wy = nby >> sum(1 for d in seq[:l] if d == 1)
        vert = D == 0
        on = np.where(vert, I % wx == 0, J % wy == 0)
        # interface = (dir, line index, index of the subdomain row / column along the line)
        key = np.stack([D, np.where(vert, I, J), np.where(vert, J // wy, I // wx)], axis=1)
        _, inv = np.unique(key[on], axis=0, return_inverse=True)
        iface[l, on] = inv.ravel()
        first[(first < 0) & on] = l
    assert np.all(first >= 1) and np.all(iface[L] >= 0)
    return first, iface, L


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class HSOMS2D:
    """
    Normalized nested dissection of the 2D SOMS system Sii (see module doc).

    Sii        : interior SOMS matrix (csr) from SOMS2D_csr.SOMS_solver_sparse
                 with the same nbx, nby, px, py (global_dofs ordering).
    xfirst     : first split in x (paper, Fig. 2.1) or in y.
    keep_systems : keep S^(k) of every stage (self.systems) for inspection,
                 e.g. to reproduce Fig. 3.2 (scipy backend only).
    backend    : 'torch' (block-sparse dense kernels, nd_torch; default) or
                 'scipy' (the sparse implementation below).
    device     : torch device for backend='torch'.
    expl_inverse : torch backend: apply D^{-1} as explicit inverses (matrix
                 products) in both the factorization and the solve instead of
                 through LU factors (faster, less stable near resonances; default False).
    dbg        : > 0 prints per-stage statistics and checks the identity
                 diagonals (S_ee = I, and S^(L-1) = I at the top).

    After construction:  u_i = self.solve(rhs)   (rhs (n_i,) or (n_i, nrhs)).
    """

    def __init__(self, Sii, nbx, nby, px, py, Lx=1., Ly=1., xfirst=True,
                 keep_systems=False, dbg=0, backend='torch', device='cpu', expl_inverse=False):
        tic0 = time.time()
        _, _, _, edges = soms2d.global_dofs(nbx, nby, px, py, Lx, Ly)
        ied = [e for e in edges if not e[5]]
        n_i = sum(e[4] for e in ied)
        if Sii.shape != (n_i, n_i):
            raise ValueError(f"Sii has shape {Sii.shape}, expected ({n_i}, {n_i}) "
                             f"for nbx={nbx}, nby={nby}, px={px}, py={py}")
        self.n = n_i
        self.first, self.iface, self.L = interface_hierarchy(ied, nbx, nby, xfirst)
        dof_edge = np.repeat(np.arange(len(ied)), [e[4] for e in ied])   # edge of each interior DOF
        self.stage_of_dof = self.L - self.first[dof_edge] + 1

        self._impl = None
        if backend == 'torch':                  # block-sparse torch version (nd_torch)
            try:
                from .nd_torch import NormalizedNDTorch
            except ImportError:
                from nd_torch import NormalizedNDTorch
            self._impl = NormalizedNDTorch(Sii, self.first[dof_edge], self.iface[:, dof_edge],
                                           self.L, device=device, dbg=dbg, name="HSOMS2D",
                                           expl_inverse=expl_inverse)
            self.top, self.stages, self.stats = self._impl.top, self._impl.stages, self._impl.stats
            self.systems = None
            self.t_build = time.time() - tic0
            return
        if backend != 'scipy':
            raise ValueError(f"unknown backend {backend!r}")

        S = sp.csr_matrix(Sii, dtype=float)
        cur = np.arange(n_i)                    # interior indices of the current unknowns
        cur_edge = dof_edge.copy()
        self.stages, self.stats = [], []
        self.systems = [(cur.copy(), S)] if keep_systems else None

        for l in range(self.L, 1, -1):          # stage k = L - l + 1
            tic = time.time()
            e_loc = np.where(self.first[cur_edge] == l)[0]
            r_loc = np.where(self.first[cur_edge] < l)[0]
            See = S[e_loc][:, e_loc]
            Ser = S[e_loc][:, r_loc].tocsr()
            Sre = S[r_loc][:, e_loc].tocsr()
            Srr = S[r_loc][:, r_loc]
            if dbg > 0:
                dev = abs(See - sp.eye(len(e_loc))).max() if len(e_loc) else 0.
                if dev > 1e-10:
                    print(f"HSOMS2D warning: stage {self.L - l + 1}: |S_ee - I|_max = {dev:.2e}")
            T = (Srr - Sre @ Ser).tocsr()

            groups = self.iface[l - 1][cur_edge[r_loc]]
            assert np.all(groups >= 0)
            S, blocks = self._normalize(T, groups)

            self.stages.append(dict(level=l, e_loc=e_loc, r_loc=r_loc, Ser=Ser, Sre=Sre,
                                    blocks=blocks, e=cur[e_loc]))
            cur, cur_edge = cur[r_loc], cur_edge[r_loc]
            if keep_systems:
                self.systems.append((cur.copy(), S))
            st = dict(stage=self.L - l + 1, level=l, n_e=len(e_loc), n_r=len(r_loc),
                      n_blocks=len(blocks), max_block=max(len(b[0]) for b in blocks),
                      nnz=S.nnz, t=time.time() - tic)
            self.stats.append(st)
            if dbg > 0:
                print(f"HSOMS2D stage {st['stage']:2d} (level {l:2d}): eliminated {st['n_e']:7d}, "
                      f"remaining {st['n_r']:7d} in {st['n_blocks']:5d} interfaces "
                      f"(max {st['max_block']:5d}), nnz(S) = {st['nnz']:9d}, {st['t']:.2f}s")

        self.top = cur                          # the top-level separator (level-1 interface)
        if dbg > 0 and self.L >= 1:
            dev = abs(S - sp.eye(S.shape[0])).max() if S.shape[0] else 0.
            print(f"HSOMS2D: top separator {len(cur)} DOFs, |S^(L-1) - I|_max = {dev:.2e}, "
                  f"build {time.time() - tic0:.2f}s, stored nnz = {self.nnz_factors()}")
        self.t_build = time.time() - tic0

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(T, groups):
        """S = D^{-1} T with D the block diagonal of T over `groups`; the
        diagonal blocks of S are set to exactly I.  Returns S (csr) and the
        LU factors of the blocks [(rows, lu)]."""
        n = T.shape[0]
        order = np.argsort(groups, kind='stable')
        _, starts = np.unique(groups[order], return_index=True)
        ri, ci, vi, blocks = [], [], [], []
        for rows in np.split(order, starts[1:]):
            sub = T[rows]
            cols = np.union1d(sub.indices, rows)
            A = sub[:, cols].toarray()
            loc = np.searchsorted(cols, rows)
            lu = sla.lu_factor(A[:, loc])
            X = sla.lu_solve(lu, A)
            X[:, loc] = np.eye(len(rows))
            ri.append(np.repeat(rows, len(cols)))
            ci.append(np.tile(cols, len(rows)))
            vi.append(X.ravel())
            blocks.append((rows, lu))
        S = sp.csr_matrix((np.concatenate(vi), (np.concatenate(ri), np.concatenate(ci))),
                          shape=(n, n))
        return S, blocks

    def nnz_factors(self):
        """Stored entries: S_er, S_re of every stage + the dense diagonal blocks."""
        if self._impl is not None:
            return self._impl.nnz_factors()
        return int(sum(s['Ser'].nnz + s['Sre'].nnz + sum(len(r) ** 2 for r, _ in s['blocks'])
                       for s in self.stages))

    # ------------------------------------------------------------------
    def solve(self, b, profile=False):
        """Solve Sii u = b.  profile: torch backend only.  b: (n_i,) or (n_i, nrhs)."""
        if self._impl is not None:
            return self._impl.solve(b, profile=profile)
        b = np.asarray(b, dtype=float)
        vec = b.ndim == 1
        f = b.reshape(self.n, -1).copy()
        fes = []
        for st in self.stages:                       # upward: eliminate + normalize
            fe = f[st['e_loc']]
            fr = f[st['r_loc']] - st['Sre'] @ fe
            for rows, lu in st['blocks']:
                fr[rows] = sla.lu_solve(lu, fr[rows])
            fes.append(fe)
            f = fr
        u = f                                        # top separator: S^(L-1) = I
        for st, fe in zip(reversed(self.stages), reversed(fes)):   # downward
            v = np.empty((len(st['e_loc']) + len(st['r_loc']), u.shape[1]))
            v[st['r_loc']] = u
            v[st['e_loc']] = fe - st['Ser'] @ u
            u = v
        return u.ravel() if vec else u


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def HSOMS_solver(px, py, nbx, nby, Lx=1., Ly=1., xfirst=True, keep_systems=False,
                 dbg=0, backend='torch', device='cpu', expl_inverse=False, **soms_kwargs):
    """
    Assemble the 2D SOMS system (SOMS2D_csr.SOMS_solver_sparse; soms_kwargs
    are passed on: coeffs, ct_pde, forcing, weighted, p_factor, device, chunk)
    and factor it by normalized nested dissection.

    Returns H, Sib, ftild, XYtot, Ii, Ib;  u_i = H.solve(-Sib @ u_b + ftild[Ii]).
    """
    Sii, Sib, ftild, XYtot, Ii, Ib = soms2d.SOMS_solver_sparse(
        px, py, nbx, nby, Lx, Ly, dbg=dbg, **soms_kwargs)
    H = HSOMS2D(Sii, nbx, nby, px, py, Lx, Ly, xfirst=xfirst,
                keep_systems=keep_systems, dbg=dbg, backend=backend, device=device,
                expl_inverse=expl_inverse)
    return H, Sib, ftild, XYtot, Ii, Ib
