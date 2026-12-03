"""
Torch versions of the nested dissection factorizations of nd_core (same
algorithms, same hierarchy, same results up to round-off):

    NormalizedNDTorch   normalized nested dissection (SOMS systems)
    BlockNDTorch        ordinary block nested dissection (HPS systems)

Factorization.  The system is kept per interface of the current level as a
row of dense blocks, rows[a][b] = S[dofs(a), dofs(b)], and each step is a
dense kernel:

    per eliminated interface e:
        L_e = [S[a, e]]_a  (stacked rows),   R_e = [S[e, b]]_b  (stacked columns)
        S[a, b] -= (L_e @ R_e)[a, b]                      (one GEMM)
    merge into the next level: child blocks placed in one row panel per parent;
    NND:      S[A, :] <- D_A^{-1} S[A, :]                 (one LU + solve per A)
    block ND: W_e = A_ee^{-1} [A[e, b]]_b                 (one LU + solve per e)

NND stores S - I on the diagonal (identity implicit).  Block ND stores the
diagonal blocks explicitly.

Solve (HPS style).  One flat vector x (n, nrhs) in the original DOF order and,
per stage, the fused matrices L_e, R_e / W_e and the LU factors, stacked by
shape.  Every stage is a handful of batched torch calls:

    gather x at index tensors -> torch.bmm / batched torch.linalg.lu_solve
                              -> index_add_ / index assignment back into x

    NND,      up:   x[rows(L_e)] -= L_e x[e]        x[A] <- D_A^{-1} x[A]
              down: x[e]         -= R_e x[cols(R_e)]
    block ND, up:   x[e] <- A_ee^{-1} x[e]          x[rows(L_e)] -= L_e x[e]
              down: x[e]         -= W_e x[cols(W_e)]

Torch's default threading is used as is.

Inputs as for nd_core: a scipy sparse matrix, per-DOF elimination levels
dof_first (n,), per-DOF interface ids dof_iface (L + 1, n), and L.
float64 (complex128 for complex matrices) throughout.
"""

import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch


def _dtype_of(S):
    return torch.complex128 if np.iscomplexobj(S.data) else torch.float64


def _sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def _offsets(sizes):
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)


# ---------------------------------------------------------------------------
# Block structure used during the factorization
# ---------------------------------------------------------------------------

def _initial_rows(S, ids, dev, dt, subtract_identity):
    """Dense block rows of S over the interfaces `ids` (per-DOF ids)."""
    S = sp.csr_matrix(S)
    order = np.argsort(ids, kind='stable')
    uid, start, cnt = np.unique(ids[order], return_index=True, return_counts=True)
    Sp = S[order][:, order].tocsr()
    blk_of_pos = np.repeat(np.arange(len(uid)), cnt)
    rows, dofs = {}, {}
    for k, a in enumerate(uid):
        a = int(a)
        s0, s1 = start[k], start[k] + cnt[k]
        dofs[a] = order[s0:s1]
        sub = Sp[s0:s1]
        cb = np.unique(blk_of_pos[sub.indices])
        ra = {}
        if len(cb):
            cols = np.concatenate([np.arange(start[c], start[c] + cnt[c]) for c in cb])
            dense = torch.from_numpy(np.ascontiguousarray(sub[:, cols].toarray())).to(dev, dt)
            for c, part in zip(cb, torch.split(dense, [int(cnt[c]) for c in cb], dim=1)):
                b = int(uid[c])
                if b == a and subtract_identity:
                    part = part - torch.eye(part.shape[0], dtype=dt, device=dev)
                    if not torch.any(part != 0):
                        continue
                ra[b] = part
        rows[a] = ra
    return rows, dofs


def _column_lists(rows, E):
    """For every e in E, the non-eliminated interfaces a with a block (a, e)."""
    Eset = set(E)
    colsof = defaultdict(list)
    for a, ra in rows.items():
        if a in Eset:
            continue
        for b in ra:
            if b in Eset:
                colsof[b].append(a)
    return colsof


def _scatter_update(rows, As, a_sizes, Bs, b_sizes, U):
    """rows[a][b] -= U[a, b] for a in As, b in Bs, with U = L_e @ R_e (or L_e @ W_e)
    laid out by the row sizes of As and the column sizes of Bs."""
    ro, co = _offsets(a_sizes), _offsets(b_sizes)
    for i, a in enumerate(As):
        ra = rows[a]
        for j, b in enumerate(Bs):
            blk = U[ro[i]:ro[i + 1], co[j]:co[j + 1]]
            ra[b] = ra[b] - blk if b in ra else -blk


def _merge(rows, dofs, parent_of, dev, dt):
    """
    Merge the interfaces of the current level into their parents: one dense
    row panel per parent A, panel[A][B] = S[dofs(A), dofs(B)].  The child rows
    are freed as soon as their parent's panel is built.  Returns new rows, new
    dofs, and [(A, children, child sizes)].
    """
    children = defaultdict(list)
    for a in rows:
        children[parent_of[a]].append(a)
    psize, pos = {}, {}
    for A, ch in children.items():
        off = _offsets([len(dofs[a]) for a in ch])
        psize[A] = int(off[-1])
        for a, o in zip(ch, off[:-1]):
            pos[a] = (A, int(o))
    newrows, newdofs, info = {}, {}, []
    for A, ch in children.items():
        sizes = [len(dofs[a]) for a in ch]
        off = _offsets(sizes)
        panel = {}
        for i, a in enumerate(ch):
            for b, blk in rows[a].items():
                B, ob = pos[b]
                if B not in panel:
                    panel[B] = torch.zeros(psize[A], psize[B], dtype=dt, device=dev)
                panel[B][off[i]:off[i + 1], ob:ob + blk.shape[1]] += blk
        for a in ch:
            rows[a] = None
        newrows[A] = panel
        newdofs[A] = np.concatenate([dofs[a] for a in ch])
        info.append((A, ch, sizes))
    return newrows, newdofs, info


# ---------------------------------------------------------------------------
# Stacked (batched) operators for the solve
# ---------------------------------------------------------------------------

def _stack_matvecs(items, dev):
    """items: [(M (m x s), out_idx (m,), in_idx (s,))].  Grouped by shape into
    [(M_stack (B, m, s), out (B*m,), inp (B, s))]."""
    groups = defaultdict(list)
    for M, out, inp in items:
        groups[tuple(M.shape)].append((M, out, inp))
    res = []
    for g in groups.values():
        Ms = torch.stack([M for M, _, _ in g])
        out = torch.as_tensor(np.concatenate([o for _, o, _ in g]), device=dev)
        inp = torch.as_tensor(np.stack([i for _, _, i in g]), device=dev)
        res.append((Ms, out, inp))
    return res


def _stack_lus(items, dev):
    """items: [(LU (s x s), piv (s,), idx (s,))].  Grouped by size into
    [(LU_stack (B, s, s), piv_stack (B, s), idx (B, s))]."""
    groups = defaultdict(list)
    for LU, piv, idx in items:
        groups[LU.shape[0]].append((LU, piv, idx))
    res = []
    for g in groups.values():
        res.append((torch.stack([LU for LU, _, _ in g]), torch.stack([p for _, p, _ in g]),
                    torch.as_tensor(np.stack([i for _, _, i in g]), device=dev)))
    return res


def _stack_inverses(items, dev):
    """items: [(Dinv (s x s), idx (s,))].  Grouped by size into
    [(Dinv_stack (B, s, s), idx (B, s))]."""
    groups = defaultdict(list)
    for Dinv, idx in items:
        groups[Dinv.shape[0]].append((Dinv, idx))
    return [(torch.stack([M for M, _ in g]),
             torch.as_tensor(np.stack([i for _, i in g]), device=dev)) for g in groups.values()]


def _apply_inverses(x, groups, cast):
    """x[idx] <- Dinv @ x[idx] for every stacked group (explicit inverses)."""
    for Ms, idx in groups:
        x[idx] = torch.bmm(cast(Ms), x[idx])


def _apply_matvecs(x, groups, cast):
    """x[out] -= M @ x[inp] for every stacked group (index_add_ accumulates)."""
    for Ms, out, inp in groups:
        Y = torch.bmm(cast(Ms), x[inp])                     # (B, m, nrhs)
        x.index_add_(0, out, Y.reshape(-1, x.shape[1]), alpha=-1)


def _apply_lus(x, groups, cast):
    """x[idx] <- LU^{-1} x[idx] for every stacked group."""
    for LUs, pivs, idx in groups:
        x[idx] = torch.linalg.lu_solve(cast(LUs), pivs, x[idx])


def _numel_groups(groups):
    return int(sum(g[0].numel() for g in groups))


class _Timer:
    """Optional per-stage / per-phase timing of a solve (profile=True)."""

    def __init__(self, on, dev, itemsize):
        self.on, self.dev, self.itemsize = on, dev, itemsize
        self.rows = []

    def run(self, stage, phase, fn, groups):
        if not self.on:
            fn()
            return
        _sync(self.dev)
        t0 = time.perf_counter()
        fn()
        _sync(self.dev)
        self.rows.append((stage, phase, time.perf_counter() - t0, len(groups),
                          sum(g[0].shape[0] for g in groups), _numel_groups(groups)))

    def report(self, name):
        if not self.on:
            return None
        print(f"\n{name} solve profile")
        print(f"{'stage':>6s} {'phase':<16s}{'groups':>7s}{'blocks':>8s}{'M entries':>11s}"
              f"{'time[s]':>10s}{'GB/s':>8s}")
        tot = defaultdict(lambda: [0., 0, 0, 0])
        for stg, ph, t, ng, nb, ne in self.rows:
            for k in (ph, 'TOTAL'):
                tot[k][0] += t; tot[k][1] += ng; tot[k][2] += nb; tot[k][3] += ne
            print(self._line(str(stg), ph, t, ng, nb, ne))
        print("-" * 66)
        for ph, (t, ng, nb, ne) in tot.items():
            print(self._line('all', ph, t, ng, nb, ne))
        return self.rows

    def _line(self, stg, ph, t, ng, nb, ne):
        gbs = ne * self.itemsize / t / 1e9 if t > 0 and ne else 0.
        return f"{stg:>6s} {ph:<16s}{ng:7d}{nb:8d}{ne / 1e6:11.2f}{t:10.4f}{gbs:8.2f}"


# ---------------------------------------------------------------------------
# Common part
# ---------------------------------------------------------------------------

class _TorchND:

    def _setup(self, S, dof_first, L, device, name):
        self.dev = torch.device(device)
        self.dt = _dtype_of(S)
        self.n, self.L, self.name = S.shape[0], L, name
        self.dof_first = np.asarray(dof_first)
        self.stage_of_dof = L - self.dof_first + 1
        self.stages, self.stats = [], []

    def _first(self, dofs, a):
        return int(self.dof_first[dofs[a][0]])

    def _stat(self, l, elim, remain, rows, tic, dbg):
        """elim: sizes of the interfaces eliminated at level l; remain: sizes of
        the level-(l-1) interfaces the remaining unknowns form."""
        _sync(self.dev)
        nnz = sum(b.numel() for ra in rows.values() for b in ra.values())
        st = dict(stage=self.L - l + 1, level=l,
                  n_e=int(sum(elim)), e_ifaces=len(elim), e_max=max(elim, default=0),
                  n_r=int(sum(remain)), r_ifaces=len(remain), r_max=max(remain, default=0),
                  nnz=int(nnz), t=time.time() - tic)
        self.stats.append(st)
        if dbg > 0:
            print(f"{self.name} stage {st['stage']:2d} (level {l:2d}): "
                  f"eliminated {st['n_e']:8d} in {st['e_ifaces']:5d} ifaces (max {st['e_max']:6d}), "
                  f"remaining {st['n_r']:8d} in {st['r_ifaces']:5d} level-{l - 1} ifaces "
                  f"(max {st['r_max']:6d}), stored S {st['nnz']:11d}, {st['t']:.2f}s", flush=True)

    def nnz_factors(self):
        return int(sum(_numel_groups(g) for st in self.stages for g in st.values()))

    def _begin_solve(self, b):
        b = np.asarray(b)
        vec = b.ndim == 1
        dt = torch.complex128 if (np.iscomplexobj(b) or self.dt == torch.complex128) else torch.float64
        x = torch.as_tensor(b.reshape(self.n, -1)).to(self.dev, dt).clone()
        cast = (lambda t: t.to(dt)) if dt != self.dt else (lambda t: t)
        return x, vec, cast

    @staticmethod
    def _end_solve(x, vec):
        out = x.cpu().numpy()
        return out.ravel() if vec else out


# ---------------------------------------------------------------------------
# Normalized nested dissection
# ---------------------------------------------------------------------------

class NormalizedNDTorch(_TorchND):
    """
    Normalized nested dissection (see nd_core.NormalizedND) in torch.
    u = self.solve(b), b (n,) or (n, nrhs) numpy; returns numpy.

    expl_inverse : False (default): D^{-1} is applied through the LU factors of D
                   everywhere (panel normalization D^{-1} T in the factorization,
                   triangular solves in the solve).  True: D^{-1} is formed
                   explicitly from the LU and applied by matrix products
                   everywhere (D^{-1} @ T in the factorization, torch.bmm in the
                   solve): faster, but not backward stable, so less accurate when
                   D is ill-conditioned (near resonances).
    """

    def __init__(self, S, dof_first, dof_iface, L, device='cpu', dbg=0, name="NND-torch",
                 expl_inverse=False):
        tic0 = time.time()
        self._setup(S, dof_first, L, device, name)
        self.expl_inverse = expl_inverse
        dev, dt = self.dev, self.dt
        rows, dofs = _initial_rows(S, dof_iface[L], dev, dt, subtract_identity=True)

        for l in range(L, 1, -1):
            tic = time.time()
            E = [a for a in rows if self._first(dofs, a) == l]
            Eset = set(E)
            colsof = _column_lists(rows, E)
            up, down = [], []
            for e in E:
                re_ = rows[e]
                if dbg > 0 and any(b in Eset for b in re_):
                    print(f"{name} warning: stage {L - l + 1}: S_ee is not the identity")
                Bs = [b for b in re_ if b not in Eset]
                As = colsof[e]
                Le = torch.cat([rows[a][e] for a in As], 0) if As else None
                Re = torch.cat([re_[b] for b in Bs], 1) if Bs else None
                if Le is not None and Re is not None:
                    _scatter_update(rows, As, [len(dofs[a]) for a in As],
                                    Bs, [len(dofs[b]) for b in Bs], Le @ Re)
                if Le is not None:
                    up.append((Le, np.concatenate([dofs[a] for a in As]), dofs[e]))
                if Re is not None:
                    down.append((Re, dofs[e], np.concatenate([dofs[b] for b in Bs])))
            e_sizes = [len(dofs[e]) for e in E]
            for e in E:
                del rows[e]
            for ra in rows.values():
                for e in E:
                    ra.pop(e, None)

            # merge into the level-(l-1) interfaces and normalize
            parent_of = {a: int(dof_iface[l - 1][dofs[a][0]]) for a in rows}
            rows, dofs, info = _merge(rows, dofs, parent_of, dev, dt)
            norm = []
            for A, ch, sizes in info:
                panel = rows[A]
                sA = int(sum(sizes))
                D = panel.pop(A, None)
                eye = torch.eye(sA, dtype=dt, device=dev)
                LU, piv = torch.linalg.lu_factor(eye if D is None else D + eye)
                if expl_inverse:                      # D^{-1} from the LU, used everywhere below
                    Dinv = torch.linalg.lu_solve(LU, piv, eye)
                    del LU, piv
                Bs = list(panel)
                if Bs:
                    TA = torch.cat([panel[B] for B in Bs], 1)
                    X = Dinv @ TA if expl_inverse else torch.linalg.lu_solve(LU, piv, TA)
                    rows[A] = dict(zip(Bs, torch.split(X, [panel[B].shape[1] for B in Bs], dim=1)))
                else:
                    rows[A] = {}
                norm.append((Dinv, dofs[A]) if expl_inverse else (LU, piv, dofs[A]))
            self.stages.append(dict(up=_stack_matvecs(up, dev),
                                    norm=_stack_inverses(norm, dev) if expl_inverse
                                    else _stack_lus(norm, dev),
                                    down=_stack_matvecs(down, dev)))
            self._stat(l, e_sizes, [int(sum(s)) for _, _, s in info], rows, tic, dbg)

        assert len(rows) == 1, "top level should consist of one interface"
        (A_top, r_top), = rows.items()
        if dbg > 0 and r_top:
            print(f"{name} warning: top-level system has {len(r_top)} off-diagonal blocks")
        self.top = dofs[A_top]
        _sync(dev)
        self.t_build = time.time() - tic0
        if dbg > 0:
            print(f"{name}: top separator {len(self.top)} DOFs, build {self.t_build:.2f}s, "
                  f"stored nnz = {self.nnz_factors()}")

    def solve(self, b, profile=False):
        """Solve S u = b.  profile=True prints the time per stage and phase."""
        x, vec, cast = self._begin_solve(b)
        T = _Timer(profile, self.dev, 16 if x.is_complex() else 8)
        for k, st in enumerate(self.stages, 1):                       # upward
            T.run(k, 'up: S_re', lambda: _apply_matvecs(x, st['up'], cast), st['up'])
            T.run(k, 'up: D^-1', lambda: (_apply_inverses if self.expl_inverse else _apply_lus)(
                x, st['norm'], cast), st['norm'])
        for k in range(len(self.stages), 0, -1):                      # downward (top: S = I)
            st = self.stages[k - 1]
            T.run(k, 'down: S_er', lambda: _apply_matvecs(x, st['down'], cast), st['down'])
        self.last_profile = T.report(self.name)
        return self._end_solve(x, vec)


# ---------------------------------------------------------------------------
# Ordinary block nested dissection
# ---------------------------------------------------------------------------

class BlockNDTorch(_TorchND):
    """
    Block nested dissection (see nd_core.BlockND) in torch.
    u = self.solve(b), b (n,) or (n, nrhs) numpy; returns numpy.
    """

    def __init__(self, A, dof_first, dof_iface, L, device='cpu', dbg=0, name="BND-torch"):
        tic0 = time.time()
        self._setup(A, dof_first, L, device, name)
        dev, dt = self.dev, self.dt
        rows, dofs = _initial_rows(A, dof_iface[L], dev, dt, subtract_identity=False)

        for l in range(L, 0, -1):
            tic = time.time()
            if l < L:                                                 # level l+1 -> level l
                parent_of = {a: int(dof_iface[l][dofs[a][0]]) for a in rows}
                rows, dofs, _ = _merge(rows, dofs, parent_of, dev, dt)
            E = [a for a in rows if self._first(dofs, a) == l]
            Eset = set(E)
            colsof = _column_lists(rows, E)
            lus, up, down = [], [], []
            for e in E:
                re_ = rows[e]
                if dbg > 0 and any(b in Eset and b != e for b in re_):
                    print(f"{name} warning: stage {L - l + 1}: A_ee couples different interfaces")
                LU, piv = torch.linalg.lu_factor(re_[e])
                Bs = [b for b in re_ if b not in Eset]
                As = colsof[e]
                We = torch.linalg.lu_solve(LU, piv, torch.cat([re_[b] for b in Bs], 1)) if Bs else None
                Le = torch.cat([rows[a][e] for a in As], 0) if As else None
                if Le is not None and We is not None:
                    _scatter_update(rows, As, [len(dofs[a]) for a in As],
                                    Bs, [len(dofs[b]) for b in Bs], Le @ We)
                lus.append((LU, piv, dofs[e]))
                if Le is not None:
                    up.append((Le, np.concatenate([dofs[a] for a in As]), dofs[e]))
                if We is not None:
                    down.append((We, dofs[e], np.concatenate([dofs[b] for b in Bs])))
            e_sizes = [len(dofs[e]) for e in E]
            top_dofs = np.concatenate([dofs[e] for e in E])
            for e in E:
                del rows[e]
                del dofs[e]
            for ra in rows.values():
                for e in E:
                    ra.pop(e, None)
            self.stages.append(dict(lu=_stack_lus(lus, dev), up=_stack_matvecs(up, dev),
                                    down=_stack_matvecs(down, dev)))
            remain = defaultdict(int)                                 # remaining, at level l - 1
            if l > 1:
                for d_ in dofs.values():
                    remain[int(dof_iface[l - 1][d_[0]])] += len(d_)
            self._stat(l, e_sizes, list(remain.values()), rows, tic, dbg)

        self.top = top_dofs
        _sync(dev)
        self.t_build = time.time() - tic0
        if dbg > 0:
            print(f"{name}: top separator {len(self.top)} DOFs, build {self.t_build:.2f}s, "
                  f"stored nnz = {self.nnz_factors()}")

    def solve(self, b, profile=False):
        """Solve A u = b.  profile=True prints the time per stage and phase."""
        x, vec, cast = self._begin_solve(b)
        T = _Timer(profile, self.dev, 16 if x.is_complex() else 8)
        for k, st in enumerate(self.stages, 1):                       # upward
            T.run(k, 'up: A_ee^-1', lambda: _apply_lus(x, st['lu'], cast), st['lu'])
            T.run(k, 'up: A_re', lambda: _apply_matvecs(x, st['up'], cast), st['up'])
        for k in range(len(self.stages), 0, -1):                      # downward
            st = self.stages[k - 1]
            T.run(k, 'down: W', lambda: _apply_matvecs(x, st['down'], cast), st['down'])
        self.last_profile = T.report(self.name)
        return self._end_solve(x, vec)
