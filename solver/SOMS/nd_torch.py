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


def _value_counts(tensors):
    """[subnormal, exact zero, non-finite, total] entries over a set of tensors."""
    c = [0, 0, 0, 0]
    for t in tensors:
        a = t.abs()
        tiny = torch.finfo(a.dtype).tiny
        c[0] += int(((a > 0) & (a < tiny)).sum())
        c[1] += int((a == 0).sum())
        c[2] += int((~torch.isfinite(a)).sum())
        c[3] += a.numel()
    return c


def _print_value_table(title, rows):
    print(f"\n{title}")
    print(f"{'stage':>6s} {'kind':<28s}{'entries':>12s}{'subnormal':>11s}{'zero':>12s}{'non-finite':>11s}")
    tot = defaultdict(lambda: [0, 0, 0, 0])
    for (stg, kind), c in rows:
        print(f"{str(stg):>6s} {kind:<28s}{c[3]:12d}{c[0]:11d}{c[1]:12d}{c[2]:11d}")
        for i in range(4):
            tot[kind][i] += c[i]
    print("-" * 80)
    for kind, c in tot.items():
        print(f"{'all':>6s} {kind:<28s}{c[3]:12d}{c[0]:11d}{c[1]:12d}{c[2]:11d}")


class _SolveProfile:
    """
    Timing of the phases of a solve, per stage: wall time, number of torch
    calls, and matrix entries read (for the effective bandwidth).  Disabled:
    every method is a no-op.  On CUDA every timed section is synchronized,
    which itself costs time; read the CUDA numbers as an upper bound.
    """

    def __init__(self, on, dev, itemsize):
        self.on, self.dev, self.itemsize = on, dev, itemsize
        self.rows = defaultdict(lambda: [0., 0, 0])        # (stage, phase) -> [t, calls, entries]
        self.order = []
        self.vals = []                                     # [((stage, operand), counts)]

    def vec(self, stage, kind, tensors):
        """Value counts of the vector operands of a phase (not timed)."""
        if self.on:
            self.vals.append(((stage, kind), _value_counts(list(tensors))))

    def start(self):
        if not self.on:
            return 0.
        _sync(self.dev)
        return time.perf_counter()

    def stop(self, stage, phase, t0, calls=1, entries=0):
        if not self.on:
            return
        _sync(self.dev)
        key = (stage, phase)
        if key not in self.rows:
            self.order.append(key)
        r = self.rows[key]
        r[0] += time.perf_counter() - t0
        r[1] += calls
        r[2] += entries

    def report(self, name, phases):
        if not self.on:
            return None
        hdr = (f"{'stage':>6s} {'phase':<22s}{'calls':>9s}{'M entries':>11s}{'time[s]':>10s}"
               f"{'us/call':>10s}{'GB/s':>8s}")
        print(f"\n{name} solve profile")
        print(hdr)
        tot = defaultdict(lambda: [0., 0, 0])
        for key in self.order:
            stg, ph = key
            t, c, n = self.rows[key]
            for k2 in (ph, 'TOTAL'):
                tot[k2][0] += t; tot[k2][1] += c; tot[k2][2] += n
            print(self._line(str(stg), ph, t, c, n))
        print("-" * len(hdr))
        for ph in [p_ for p_ in phases if p_ in tot] + ['TOTAL']:
            print(self._line('all', ph, *tot[ph]))
        if self.vals:
            _print_value_table(f"{name} solve: values of the matvec vector operands", self.vals)
        return {k: tuple(v) for k, v in self.rows.items()}

    def _line(self, stg, ph, t, c, n):
        us = 1e6 * t / c if c else 0.
        gbs = n * self.itemsize / t / 1e9 if t > 0 and n else 0.
        return f"{stg:>6s} {ph:<22s}{c:9d}{n / 1e6:11.2f}{t:10.4f}{us:10.1f}{gbs:8.2f}"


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

    def _stat(self, l, elim, remain, rows, tic, dbg):
        """elim: sizes of the interfaces eliminated at level l; remain: sizes of
        the level-(l-1) interfaces the remaining unknowns form.  Both solvers
        report the same quantities."""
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
            self._stat(l, list(e_dofs.values()), [int(sum(sz)) for _, _, sz in info], rows, tic, dbg)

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

    def value_report(self):
        """Subnormal / zero / non-finite entries of the stored factors, per stage."""
        rows = []
        for k, st in enumerate(self.stages, 1):
            rows.append(((k, 'S_re'), _value_counts([b for v in st['Sre'].values() for _, b in v])))
            rows.append(((k, 'S_er'), _value_counts([b for v in st['Ser'].values() for _, b in v])))
            rows.append(((k, 'LU of D'), _value_counts([LU for _, _, _, LU, _ in st['norm']])))
        _print_value_table(f"{self.name} factors: entry values", rows)
        return rows

    def nnz_factors(self):
        tot = 0
        for st in self.stages:
            tot += sum(_numel([b for _, b in v]) for v in st['Ser'].values())
            tot += sum(_numel([b for _, b in v]) for v in st['Sre'].values())
            tot += sum(LU.numel() for _, _, _, LU, _ in st['norm'])
        return int(tot)

    def solve(self, b, profile=False):
        """Solve S u = b.  profile=True prints (and stores in self.last_profile)
        the time, number of torch calls and entries read per phase and stage."""
        P = _SolveProfile(profile, self.dev, 16 if self.dt == torch.complex128 else 8)
        t0 = P.start()
        f, vec, nrhs, dt = self._rhs(b)
        P.stop('-', 'rhs gather', t0, len(self.leaf_idx))
        cast = (lambda t: t.to(dt)) if dt != self.dt else (lambda t: t)
        fes = []
        for k, st in enumerate(self.stages, 1):              # upward
            fe = {e: f.pop(e) for e in st['E']}
            P.vec(k, 'up: f_e (S_re operand)', fe.values())
            t0 = P.start()
            nc = ne = 0
            for e, lst in st['Sre'].items():
                for a, blk in lst:
                    f[a] = f[a] - cast(blk) @ fe[e]
                    nc += 1; ne += blk.numel()
            P.stop(k, 'up: S_re matvec', t0, nc, ne)
            newf = {}
            tc = tl = 0.
            ne = 0
            for A, ch, sizes, LU, piv in st['norm']:
                t1 = P.start()
                rhs_A = torch.cat([f[a] for a in ch], 0)
                t2 = P.start()
                newf[A] = torch.linalg.lu_solve(cast(LU), piv, rhs_A)
                t3 = P.start()
                tc += t2 - t1; tl += t3 - t2; ne += LU.numel()
            if P.on:
                P.stop(k, 'up: cat (merge)', time.perf_counter() - tc, len(st['norm']))
                P.stop(k, 'up: lu_solve (D^-1)', time.perf_counter() - tl, len(st['norm']), ne)
            f = newf
            fes.append(fe)
        u = f                                                # top: S^(L-1) = I
        for k, (st, fe) in zip(range(len(self.stages), 0, -1),
                               zip(reversed(self.stages), reversed(fes))):   # downward
            t0 = P.start()
            uc = {}
            for A, ch, sizes, _, _ in st['norm']:
                for a, part in zip(ch, torch.split(u[A], sizes, dim=0)):
                    uc[a] = part
            P.stop(k, 'down: split', t0, len(st['norm']))
            P.vec(k, 'down: u_r (S_er operand)', uc.values())
            t0 = P.start()
            nc = ne = 0
            for e in st['E']:
                ue = fe[e]
                for bb, blk in st['Ser'][e]:
                    ue = ue - cast(blk) @ uc[bb]
                    nc += 1; ne += blk.numel()
                uc[e] = ue
            P.stop(k, 'down: S_er matvec', t0, nc, ne)
            u = uc
        t0 = P.start()
        out = self._out(u, nrhs, dt, vec)
        P.stop('-', 'out scatter', t0, len(self.leaf_idx))
        self.last_profile = P.report(self.name, [
            'rhs gather', 'up: S_re matvec', 'up: cat (merge)', 'up: lu_solve (D^-1)',
            'down: split', 'down: S_er matvec', 'out scatter'])
        return out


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
            remain = defaultdict(int)                       # remaining, grouped at level l - 1
            if l > 1:
                for a_, d_ in dofs.items():
                    remain[int(dof_iface[l - 1][d_[0]])] += len(d_)
            self._stat(l, list(e_dofs.values()), list(remain.values()), rows, tic, dbg)

        self.top = top_dofs
        _sync(dev)
        self.t_build = time.time() - tic0
        if dbg > 0:
            print(f"{name}: top separator {len(self.top)} DOFs, build {self.t_build:.2f}s, "
                  f"stored nnz = {self.nnz_factors()}")

    def value_report(self):
        """Subnormal / zero / non-finite entries of the stored factors, per stage."""
        rows = []
        for k, st in enumerate(self.stages, 1):
            rows.append(((k, 'A_re'), _value_counts([b for _, _, _, _, Are in st['elim'] for _, b in Are])))
            rows.append(((k, 'W'), _value_counts([b for _, _, _, Wl, _ in st['elim'] for _, b in Wl])))
            rows.append(((k, 'LU of A_ee'), _value_counts([LU for _, LU, _, _, _ in st['elim']])))
        _print_value_table(f"{self.name} factors: entry values", rows)
        return rows

    def nnz_factors(self):
        tot = 0
        for st in self.stages:
            for e, LU, piv, Wl, Are in st['elim']:
                tot += LU.numel() + _numel([b for _, b in Wl]) + _numel([b for _, b in Are])
        return int(tot)

    def solve(self, b, profile=False):
        """Solve A u = b.  profile=True prints (and stores in self.last_profile)
        the time, number of torch calls and entries read per phase and stage."""
        P = _SolveProfile(profile, self.dev, 16 if self.dt == torch.complex128 else 8)
        t0 = P.start()
        f, vec, nrhs, dt = self._rhs(b)
        P.stop('-', 'rhs gather', t0, len(self.leaf_idx))
        cast = (lambda t: t.to(dt)) if dt != self.dt else (lambda t: t)
        ys = []
        for k, st in enumerate(self.stages, 1):              # upward
            if st['merge'] is not None:
                t0 = P.start()
                f = {A: torch.cat([f[a] for a in ch], 0) for A, ch, _ in st['merge']}
                P.stop(k, 'up: cat (merge)', t0, len(st['merge']))
            y = {}
            tl = tm = 0.
            nl = ne_l = nm = ne_m = 0
            for e, LU, piv, Wl, Are in st['elim']:
                t1 = P.start()
                y[e] = torch.linalg.lu_solve(cast(LU), piv, f.pop(e))
                t2 = P.start()
                for a, blk in Are:
                    f[a] = f[a] - cast(blk) @ y[e]
                    nm += 1; ne_m += blk.numel()
                t3 = P.start()
                tl += t2 - t1; tm += t3 - t2; nl += 1; ne_l += LU.numel()
            if P.on:
                P.stop(k, 'up: lu_solve (A_ee^-1)', time.perf_counter() - tl, nl, ne_l)
                P.stop(k, 'up: A_re matvec', time.perf_counter() - tm, nm, ne_m)
            P.vec(k, 'up: y_e (A_re operand)', y.values())
            ys.append(y)
        u = {}
        for k, (st, y) in zip(range(len(self.stages), 0, -1),
                              zip(reversed(self.stages), reversed(ys))):     # downward
            P.vec(k, 'down: u_r (W operand)', u.values())
            t0 = P.start()
            nc = ne = 0
            for e, LU, piv, Wl, Are in st['elim']:
                ue = y[e]
                for bb, blk in Wl:
                    ue = ue - cast(blk) @ u[bb]
                    nc += 1; ne += blk.numel()
                u[e] = ue
            P.stop(k, 'down: W matvec', t0, nc, ne)
            if st['merge'] is not None:
                t0 = P.start()
                uc = {}
                for A, ch, sizes in st['merge']:
                    for a, part in zip(ch, torch.split(u[A], sizes, dim=0)):
                        uc[a] = part
                u = uc
                P.stop(k, 'down: split', t0, len(st['merge']))
        t0 = P.start()
        out = self._out(u, nrhs, dt, vec)
        P.stop('-', 'out scatter', t0, len(self.leaf_idx))
        self.last_profile = P.report(self.name, [
            'rhs gather', 'up: cat (merge)', 'up: lu_solve (A_ee^-1)', 'up: A_re matvec',
            'down: W matvec', 'down: split', 'out scatter'])
        return out
