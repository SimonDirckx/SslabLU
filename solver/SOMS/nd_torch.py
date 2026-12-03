"""
Block-sparse torch versions of the nested dissection factorizations of
nd_core (same algorithms, same hierarchy, same results up to round-off):

    NormalizedNDTorch   normalized nested dissection (SOMS systems)
    BlockNDTorch        ordinary block nested dissection (HPS systems)

The system is stored per interface of the current level as a row of dense
blocks,  rows[a][b] = S[dofs(a), dofs(b)]  (torch tensors on `device`), and
every operation is a dense kernel:

    Schur update, per eliminated interface e:
        U = [S[a, e]]_a  @  [S[e, b]]_b         (one GEMM: all a, b around e)
        S[a, b] -= U[a, b]
    merge to the next level: the blocks of the children of a parent
        interface are placed into one dense row panel per parent;
    normalization (NND):  S[A, :] <- D_A^{-1} S[A, :]   (one LU + solve per A)
    elimination (block ND):  W[e, :] = A_ee^{-1} A[e, :]  (one LU + solve per e)

NND stores S - I on the diagonal (identity implicit; absent after every
normalization).  Block ND stores the diagonal blocks explicitly.

Inputs are the same as for nd_core: a scipy sparse matrix, per-DOF elimination
levels dof_first (n,), per-DOF interface ids dof_iface (L + 1, n), and L.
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


def _schur_update(rows, e, As, left_blocks, Bs, right_blocks):
    """rows[a][b] -= left[a] @ right[b] for all a in As, b in Bs (one GEMM)."""
    if not As or not Bs:
        return
    U = torch.cat(left_blocks, 0) @ torch.cat(right_blocks, 1)
    ro = _offsets([blk.shape[0] for blk in left_blocks])
    co = _offsets([blk.shape[1] for blk in right_blocks])
    for i, a in enumerate(As):
        ra = rows[a]
        for j, b in enumerate(Bs):
            blk = U[ro[i]:ro[i + 1], co[j]:co[j + 1]]
            if b in ra:
                ra[b] = ra[b] - blk
            else:
                ra[b] = -blk
    del U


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


def _numel(blocks):
    return int(sum(b.numel() for b in blocks))


class _TorchND:
    """Shared set-up / bookkeeping."""

    def _setup(self, S, dof_first, L, device, name):
        self.dev = torch.device(device)
        self.dt = _dtype_of(S)
        self.n, self.L, self.name = S.shape[0], L, name
        self.dof_first = np.asarray(dof_first)
        self.stage_of_dof = L - self.dof_first + 1
        self.stages, self.stats = [], []

    def _first(self, dofs, a):
        return int(self.dof_first[dofs[a][0]])

    def _stat(self, l, n_e, n_r, n_blocks, max_block, rows, tic, dbg):
        _sync(self.dev)
        nnz = sum(b.numel() for ra in rows.values() for b in ra.values())
        st = dict(stage=self.L - l + 1, level=l, n_e=n_e, n_r=n_r, n_blocks=n_blocks,
                  max_block=max_block, nnz=int(nnz), t=time.time() - tic)
        self.stats.append(st)
        if dbg > 0:
            print(f"{self.name} stage {st['stage']:2d} (level {l:2d}): eliminated {n_e:8d}, "
                  f"remaining {n_r:8d}, {n_blocks:5d} blocks (max {max_block:6d}), "
                  f"stored S {st['nnz']:11d}, {st['t']:.2f}s", flush=True)

    def _rhs(self, b):
        b = np.asarray(b)
        vec = b.ndim == 1
        dt = torch.complex128 if (np.iscomplexobj(b) or self.dt == torch.complex128) else torch.float64
        B = torch.as_tensor(b.reshape(self.n, -1)).to(self.dev, dt)
        f = {a: B[idx] for a, idx in self.leaf_idx.items()}
        return f, vec, B.shape[1], dt

    def _out(self, u, nrhs, dt, vec):
        out = torch.zeros(self.n, nrhs, dtype=dt, device=self.dev)
        for a, idx in self.leaf_idx.items():
            out[idx] = u[a].to(dt)
        out = out.cpu().numpy()
        return out.ravel() if vec else out


class NormalizedNDTorch(_TorchND):
    """
    Normalized nested dissection (see nd_core.NormalizedND), block-sparse in
    torch.  u = self.solve(b), b (n,) or (n, nrhs) numpy; returns numpy.
    """

    def __init__(self, S, dof_first, dof_iface, L, device='cpu', dbg=0, name="NND-torch"):
        tic0 = time.time()
        self._setup(S, dof_first, L, device, name)
        dev, dt = self.dev, self.dt
        rows, dofs = _initial_rows(S, dof_iface[L], dev, dt, subtract_identity=True)
        self.leaf_idx = {a: torch.as_tensor(d, device=dev) for a, d in dofs.items()}

        for l in range(L, 1, -1):
            tic = time.time()
            E = [a for a in rows if self._first(dofs, a) == l]
            Eset = set(E)
            colsof = _column_lists(rows, E)
            Ser, Sre = {}, {}
            for e in E:
                re_ = rows[e]
                if dbg > 0:
                    bad = [b for b in re_ if b in Eset]
                    if bad:
                        dev_ = max(float(re_[b].abs().max()) for b in bad)
                        print(f"{name} warning: stage {L - l + 1}: |S_ee - I|_max = {dev_:.2e}")
                Bs = [b for b in re_ if b not in Eset]
                As = colsof[e]
                Ser[e] = [(b, re_[b]) for b in Bs]
                Sre[e] = [(a, rows[a][e].clone()) for a in As]   # own storage: frees a's panel
                _schur_update(rows, e, As, [rows[a][e] for a in As], Bs, [re_[b] for b in Bs])
            n_e = sum(len(dofs[e]) for e in E)
            e_dofs = {e: len(dofs[e]) for e in E}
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
                D = torch.eye(sA, dtype=dt, device=dev) if D is None else \
                    D + torch.eye(sA, dtype=dt, device=dev)
                LU, piv = torch.linalg.lu_factor(D)
                del D
                Bs = list(panel)
                if Bs:
                    X = torch.linalg.lu_solve(LU, piv, torch.cat([panel[B] for B in Bs], 1))
                    rows[A] = dict(zip(Bs, torch.split(X, [panel[B].shape[1] for B in Bs], dim=1)))
                else:
                    rows[A] = {}
                del panel
                norm.append((A, ch, sizes, LU, piv))
            self.stages.append(dict(level=l, E=E, e_size=e_dofs, Ser=Ser, Sre=Sre, norm=norm))
            n_r = sum(len(d) for d in dofs.values())
            self._stat(l, n_e, n_r, len(norm), max(int(sum(s)) for _, _, s in info), rows, tic, dbg)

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

    def nnz_factors(self):
        tot = 0
        for st in self.stages:
            tot += sum(_numel([b for _, b in v]) for v in st['Ser'].values())
            tot += sum(_numel([b for _, b in v]) for v in st['Sre'].values())
            tot += sum(LU.numel() for _, _, _, LU, _ in st['norm'])
        return int(tot)

    def solve(self, b):
        f, vec, nrhs, dt = self._rhs(b)
        cast = (lambda t: t.to(dt)) if dt != self.dt else (lambda t: t)
        fes = []
        for st in self.stages:                               # upward
            fe = {e: f.pop(e) for e in st['E']}
            for e, lst in st['Sre'].items():
                for a, blk in lst:
                    f[a] = f[a] - cast(blk) @ fe[e]
            newf = {}
            for A, ch, sizes, LU, piv in st['norm']:
                newf[A] = torch.linalg.lu_solve(cast(LU), piv, torch.cat([f[a] for a in ch], 0))
            f = newf
            fes.append(fe)
        u = f                                                # top: S^(L-1) = I
        for st, fe in zip(reversed(self.stages), reversed(fes)):   # downward
            uc = {}
            for A, ch, sizes, _, _ in st['norm']:
                for a, part in zip(ch, torch.split(u[A], sizes, dim=0)):
                    uc[a] = part
            for e in st['E']:
                ue = fe[e]
                for bb, blk in st['Ser'][e]:
                    ue = ue - cast(blk) @ uc[bb]
                uc[e] = ue
            u = uc
        return self._out(u, nrhs, dt, vec)


class BlockNDTorch(_TorchND):
    """
    Block nested dissection (see nd_core.BlockND), block-sparse in torch.
    u = self.solve(b), b (n,) or (n, nrhs) numpy; returns numpy.
    """

    def __init__(self, A, dof_first, dof_iface, L, device='cpu', dbg=0, name="BND-torch"):
        tic0 = time.time()
        self._setup(A, dof_first, L, device, name)
        dev, dt = self.dev, self.dt
        rows, dofs = _initial_rows(A, dof_iface[L], dev, dt, subtract_identity=False)
        self.leaf_idx = {a: torch.as_tensor(d, device=dev) for a, d in dofs.items()}

        for l in range(L, 0, -1):
            tic = time.time()
            merge = None
            if l < L:                                        # level-(l+1) -> level-l interfaces
                parent_of = {a: int(dof_iface[l][dofs[a][0]]) for a in rows}
                rows, dofs, merge = _merge(rows, dofs, parent_of, dev, dt)
            E = [a for a in rows if self._first(dofs, a) == l]
            Eset = set(E)
            colsof = _column_lists(rows, E)
            elim = []
            for e in E:
                re_ = rows[e]
                if dbg > 0:
                    bad = [b for b in re_ if b in Eset and b != e]
                    if bad:
                        print(f"{name} warning: stage {L - l + 1}: A_ee couples different interfaces")
                LU, piv = torch.linalg.lu_factor(re_[e])
                Bs = [b for b in re_ if b not in Eset]
                As = colsof[e]
                if Bs:
                    W = torch.linalg.lu_solve(LU, piv, torch.cat([re_[b] for b in Bs], 1))
                    Wb = list(torch.split(W, [re_[b].shape[1] for b in Bs], dim=1))
                else:
                    Wb = []
                Are = [(a, rows[a][e].clone()) for a in As]      # own storage: frees a's panel
                _schur_update(rows, e, As, [blk for _, blk in Are], Bs, Wb)
                elim.append((e, LU, piv, list(zip(Bs, Wb)), Are))
            n_e = sum(len(dofs[e]) for e in E)
            e_dofs = {e: len(dofs[e]) for e in E}
            top_dofs = np.concatenate([dofs[e] for e in E])
            for e in E:
                del rows[e]
                del dofs[e]
            for ra in rows.values():
                for e in E:
                    ra.pop(e, None)
            self.stages.append(dict(level=l, merge=merge, elim=elim, e_size=e_dofs))
            n_r = sum(len(d) for d in dofs.values())
            self._stat(l, n_e, n_r, len(E), max(e_dofs.values()), rows, tic, dbg)

        self.top = top_dofs
        _sync(dev)
        self.t_build = time.time() - tic0
        if dbg > 0:
            print(f"{name}: top separator {len(self.top)} DOFs, build {self.t_build:.2f}s, "
                  f"stored nnz = {self.nnz_factors()}")

    def nnz_factors(self):
        tot = 0
        for st in self.stages:
            for e, LU, piv, Wl, Are in st['elim']:
                tot += LU.numel() + _numel([b for _, b in Wl]) + _numel([b for _, b in Are])
        return int(tot)

    def solve(self, b):
        f, vec, nrhs, dt = self._rhs(b)
        cast = (lambda t: t.to(dt)) if dt != self.dt else (lambda t: t)
        ys = []
        for st in self.stages:                               # upward
            if st['merge'] is not None:
                f = {A: torch.cat([f[a] for a in ch], 0) for A, ch, _ in st['merge']}
            y = {}
            for e, LU, piv, Wl, Are in st['elim']:
                y[e] = torch.linalg.lu_solve(cast(LU), piv, f.pop(e))
                for a, blk in Are:
                    f[a] = f[a] - cast(blk) @ y[e]
            ys.append(y)
        u = {}
        for st, y in zip(reversed(self.stages), reversed(ys)):     # downward
            for e, LU, piv, Wl, Are in st['elim']:
                ue = y[e]
                for bb, blk in Wl:
                    ue = ue - cast(blk) @ u[bb]
                u[e] = ue
            if st['merge'] is not None:
                uc = {}
                for A, ch, sizes in st['merge']:
                    for a, part in zip(ch, torch.split(u[A], sizes, dim=0)):
                        uc[a] = part
                u = uc
        return self._out(u, nrhs, dt, vec)
