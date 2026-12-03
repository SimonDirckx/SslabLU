"""
Dimension-independent pieces of the multilevel (nested dissection) solvers:

    split_schedule, faces_from_points, interface_hierarchy
        the box hierarchy of the domino paper in d = 2 or 3 dimensions;
    NormalizedND
        normalized nested dissection (identity diagonals, SOMS systems);
    BlockND
        ordinary block nested dissection (HPS systems).

Hierarchy
    nb_a = 2^m_a boxes along axis a, L = sum_a m_a levels.  Level l has 2^l
    equal subdomains, obtained by cycling the split direction through the axes
    (x, y[, z], x, ...; starting axis `first`, exhausted axes skipped).  Level L
    = the boxes, level 1 = two halves separated by the top-level separator.

    A face (an edge in 2D) is keyed (n, c_0, .., c_{d-1}): n the normal axis,
    c_n the index of the grid plane it lies in, c_a (a != n) the index of the
    box it spans along axis a.  It lies on a level-l subdomain boundary iff
    c_n is a multiple of the level-l subdomain width w_n; the level-l
    interface containing it is (n, c_n, c_a // w_a for a != n).  A face is
    eliminated at the first level at which it lies on a subdomain boundary.

Normalized ND (paper Sec. 3, Prop. 3.1), stage k = 1..L-1, level l = L-k+1:
    S = [[I, S_er], [S_re, S_rr]]   (e: interfaces first appearing at level l)
    T = S_rr - S_re S_er,  D = blockdiag of T over the level-(l-1) interfaces,
    S <- D^{-1} T.  After stage L-1, S = I on the top-level separator.

Block ND, stage k = 1..L, level l = L-k+1:
    W = A_ee^{-1} A_er (A_ee block diagonal over the eliminated interfaces),
    A <- A_rr - A_re W.  Stage L factors the top-level separator.
"""

import time

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla


# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------

def _log2(n, name):
    m = int(round(np.log2(n))) if n >= 1 else -1
    if m < 0 or 2 ** m != n:
        raise ValueError(f"{name} = {n} must be a power of 2")
    return m


def split_schedule(nbs, first=0):
    """Split axis of each level 1..L for nbs = (nb_0, .., nb_{d-1}) boxes."""
    ms = [_log2(n, f"nb[{a}]") for a, n in enumerate(nbs)]
    dim = len(nbs)
    seq, cnt, a = [], [0] * dim, first
    while any(cnt[b] < ms[b] for b in range(dim)):
        for t in range(dim):
            b = (a + t) % dim
            if cnt[b] < ms[b]:
                break
        seq.append(b)
        cnt[b] += 1
        a = (b + 1) % dim
    return seq


def faces_from_points(X, nbs, box, tol=1e-8):
    """
    Face of each skeleton point.  X (n, d), nbs (d,), box = (lo_0, .., lo_{d-1},
    hi_0, .., hi_{d-1}).  Every point must lie in exactly one grid plane
    (Gauss-Legendre faces: no nodes on face edges / box corners).
    Returns face_of (n,) and the face keys (nf, 1 + d) (see module doc).
    """
    X = np.asarray(X, dtype=float)
    dim = X.shape[1]
    nbs = np.asarray(nbs)
    lo, hi = np.asarray(box[:dim], dtype=float), np.asarray(box[dim:], dtype=float)
    s = (X - lo) / ((hi - lo) / nbs)
    on = np.abs(s - np.round(s)) < tol
    cnt = on.sum(axis=1)
    if np.any(cnt > 1):
        raise ValueError(f"{np.sum(cnt > 1)} unknowns on face edges / box corners: use "
                         "Gauss-Legendre faces")
    if np.any(cnt == 0):
        raise ValueError(f"{np.sum(cnt == 0)} unknowns not on a box face: check nbs, box")
    n = np.argmax(on, axis=1)
    idx = np.where(on, np.round(s), np.floor(s)).astype(np.int64)
    keys, face_of = np.unique(np.column_stack([n, idx]), axis=0, return_inverse=True)
    return face_of.ravel(), keys


def interface_hierarchy(keys, nbs, first=0):
    """
    For face keys (nf, 1 + d) return first (nf,): elimination level of each
    face, iface (L + 1, nf): level-l interface id of each face (-1 if not on a
    level-l boundary), and L.
    """
    seq = split_schedule(nbs, first)
    L, dim = len(seq), len(nbs)
    keys = np.asarray(keys)
    N, C = keys[:, 0], keys[:, 1:]
    rows = np.arange(len(keys))
    cn = C[rows, N]
    first_l = np.full(len(keys), -1)
    iface = -np.ones((L + 1, len(keys)), dtype=np.int64)
    for l in range(1, L + 1):
        w = np.array([nbs[a] >> seq[:l].count(a) for a in range(dim)])
        on = cn % w[N] == 0
        ik = C // w[None, :]
        ik[rows, N] = cn
        _, inv = np.unique(np.column_stack([N, ik])[on], axis=0, return_inverse=True)
        iface[l, on] = inv.ravel()
        first_l[(first_l < 0) & on] = l
    assert np.all(first_l >= 1) and np.all(iface[L] >= 0)
    return first_l, iface, L


def dof_hierarchy(X, nbs, box, first=0):
    """Per-DOF elimination level, level-l interface ids and L for points X."""
    face_of, keys = faces_from_points(X, nbs, box)
    fl, iface, L = interface_hierarchy(keys, nbs, first)
    return fl[face_of], iface[:, face_of], L, face_of, keys


def _groups(g):
    order = np.argsort(g, kind='stable')
    _, starts = np.unique(g[order], return_index=True)
    return np.split(order, starts[1:])


def _group_sizes(ids):
    return np.unique(ids, return_counts=True)[1] if len(ids) else np.zeros(0, dtype=np.int64)


def _stage_stat(name, L, l, elim, remain, nnz, t, dbg):
    """Per-stage statistics, identical fields for both solvers: elim = sizes of
    the interfaces eliminated at level l, remain = sizes of the level-(l-1)
    interfaces formed by the remaining unknowns."""
    st = dict(stage=L - l + 1, level=l,
              n_e=int(np.sum(elim)), e_ifaces=len(elim), e_max=int(np.max(elim, initial=0)),
              n_r=int(np.sum(remain)), r_ifaces=len(remain), r_max=int(np.max(remain, initial=0)),
              nnz=int(nnz), t=t)
    if dbg > 0:
        print(f"{name} stage {st['stage']:2d} (level {l:2d}): "
              f"eliminated {st['n_e']:8d} in {st['e_ifaces']:5d} ifaces (max {st['e_max']:6d}), "
              f"remaining {st['n_r']:8d} in {st['r_ifaces']:5d} level-{l - 1} ifaces "
              f"(max {st['r_max']:6d}), nnz(S) = {st['nnz']:10d}, {t:.2f}s", flush=True)
    return st


# ---------------------------------------------------------------------------
# Normalized nested dissection (SOMS)
# ---------------------------------------------------------------------------

class NormalizedND:
    """
    Normalized nested dissection of S (identity diagonal per finest-level
    interface), given per-DOF elimination levels dof_first (n,) and interface
    ids dof_iface (L + 1, n).  u = self.solve(b).
    """

    def __init__(self, S, dof_first, dof_iface, L, keep_systems=False, dbg=0, name="NND"):
        tic0 = time.time()
        S = sp.csr_matrix(S)
        self.n, self.L, self.name = S.shape[0], L, name
        self.dtype = np.result_type(S.dtype, np.float64)
        S = S.astype(self.dtype)
        self.stage_of_dof = L - dof_first + 1
        cur = np.arange(self.n)
        self.stages, self.stats = [], []
        self.systems = [(cur.copy(), S)] if keep_systems else None

        for l in range(L, 1, -1):
            tic = time.time()
            e_loc = np.where(dof_first[cur] == l)[0]
            r_loc = np.where(dof_first[cur] < l)[0]
            Ser = S[e_loc][:, r_loc].tocsr()
            Sre = S[r_loc][:, e_loc].tocsr()
            if dbg > 0 and len(e_loc):
                dev = abs(S[e_loc][:, e_loc] - sp.eye(len(e_loc))).max()
                if dev > 1e-10:
                    print(f"{name} warning: stage {L - l + 1}: |S_ee - I|_max = {dev:.2e}")
            T = (S[r_loc][:, r_loc] - Sre @ Ser).tocsr()
            groups = dof_iface[l - 1][cur[r_loc]]
            assert np.all(groups >= 0)
            S, blocks = self._normalize(T, groups)
            self.stages.append(dict(level=l, e_loc=e_loc, r_loc=r_loc, Ser=Ser, Sre=Sre,
                                    blocks=blocks, e=cur[e_loc]))
            cur = cur[r_loc]
            if keep_systems:
                self.systems.append((cur.copy(), S))
            st = _stage_stat(name, L, l, _group_sizes(dof_iface[l][self.stages[-1]['e']]),
                             np.array([len(r) for r, _ in blocks]), S.nnz, time.time() - tic, dbg)
            self.stats.append(st)

        self.top = cur
        self.t_build = time.time() - tic0
        if dbg > 0:
            dev = abs(S - sp.eye(S.shape[0])).max() if S.shape[0] else 0.
            print(f"{name}: top separator {len(cur)} DOFs, |S^(L-1) - I|_max = {dev:.2e}, "
                  f"build {self.t_build:.2f}s, stored nnz = {self.nnz_factors()}")

    @staticmethod
    def _normalize(T, groups):
        n = T.shape[0]
        ri, ci, vi, blocks = [], [], [], []
        for rows in _groups(groups):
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
        return int(sum(s['Ser'].nnz + s['Sre'].nnz + sum(len(r) ** 2 for r, _ in s['blocks'])
                       for s in self.stages))

    def solve(self, b):
        b = np.asarray(b)
        vec = b.ndim == 1
        f = b.reshape(self.n, -1).astype(np.result_type(self.dtype, b.dtype), copy=True)
        fes = []
        for st in self.stages:
            fe = f[st['e_loc']]
            fr = f[st['r_loc']] - st['Sre'] @ fe
            for rows, lu in st['blocks']:
                fr[rows] = sla.lu_solve(lu, fr[rows])
            fes.append(fe)
            f = fr
        u = f
        for st, fe in zip(reversed(self.stages), reversed(fes)):
            v = np.empty((len(st['e_loc']) + len(st['r_loc']), u.shape[1]), dtype=u.dtype)
            v[st['r_loc']] = u
            v[st['e_loc']] = fe - st['Ser'] @ u
            u = v
        return u.ravel() if vec else u


# ---------------------------------------------------------------------------
# Ordinary block nested dissection (HPS)
# ---------------------------------------------------------------------------

class BlockND:
    """
    Block nested dissection of A, given per-DOF elimination levels dof_first
    (n,) and interface ids dof_iface (L + 1, n).  u = self.solve(b).
    """

    def __init__(self, A, dof_first, dof_iface, L, dbg=0, name="BND"):
        tic0 = time.time()
        A = sp.csr_matrix(A)
        self.n, self.L, self.name = A.shape[0], L, name
        self.dtype = np.result_type(A.dtype, np.float64)
        S = A.astype(self.dtype)
        self.stage_of_dof = L - dof_first + 1
        cur = np.arange(self.n)
        self.stages, self.stats = [], []

        for l in range(L, 0, -1):
            tic = time.time()
            e_loc = np.where(dof_first[cur] == l)[0]
            r_loc = np.where(dof_first[cur] < l)[0]
            groups = dof_iface[l][cur[e_loc]]
            assert np.all(groups >= 0)
            Aee = S[e_loc][:, e_loc].tocsr()
            if dbg > 0:
                c = Aee.tocoo()
                off = groups[c.row] != groups[c.col]
                if np.any(off) and np.abs(c.data[off]).max() > 0:
                    print(f"{name} warning: stage {L - l + 1}: A_ee couples different "
                          f"interfaces (max |entry| {np.abs(c.data[off]).max():.2e})")
            Aer = S[e_loc][:, r_loc].tocsr()
            Are = S[r_loc][:, e_loc].tocsr()
            blocks, wi, wj, wv = [], [], [], []
            for rows in _groups(groups):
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
            cur = cur[r_loc]
            st = _stage_stat(name, L, l, np.array([len(r) for r, _ in blocks]),
                             _group_sizes(dof_iface[l - 1][cur]) if l > 1 else np.zeros(0, dtype=np.int64),
                             0 if S is None else S.nnz, time.time() - tic, dbg)
            self.stats.append(st)

        self.top = self.stages[-1]['e']
        self.t_build = time.time() - tic0
        if dbg > 0:
            print(f"{name}: top separator {len(self.top)} DOFs, build {self.t_build:.2f}s, "
                  f"stored nnz = {self.nnz_factors()}")

    def nnz_factors(self):
        return int(sum(s['W'].nnz + s['Are'].nnz + sum(len(r) ** 2 for r, _ in s['blocks'])
                       for s in self.stages))

    def solve(self, b):
        b = np.asarray(b)
        vec = b.ndim == 1
        f = b.reshape(self.n, -1).astype(np.result_type(self.dtype, b.dtype), copy=True)
        ys = []
        for st in self.stages:
            y = f[st['e_loc']]
            for rows, lu in st['blocks']:
                y[rows] = sla.lu_solve(lu, y[rows])
            ys.append(y)
            f = f[st['r_loc']] - st['Are'] @ y
        u = np.zeros((0, f.shape[1]), dtype=f.dtype)
        for st, y in zip(reversed(self.stages), reversed(ys)):
            v = np.empty((len(st['e_loc']) + len(st['r_loc']), y.shape[1]), dtype=y.dtype)
            v[st['r_loc']] = u
            v[st['e_loc']] = y - st['W'] @ u
            u = v
        return u.ravel() if vec else u
