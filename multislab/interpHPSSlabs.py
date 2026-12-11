"""
Point evaluation of an OMS solution with hpsalt (HPS) local solvers, solving
only the leaf boxes that contain evaluation points.

    vals = interpHPSSlabs.interp(OMS, uhat, pts)

OMS.interp / OMS.reconstruct lift every requested double slab to its full
volume grid (a dense leaf solve in EVERY box), and use every double slab
(owner = nearest centre).  For a few planes or lines through a large slab
most of that work is wasted.  Here:

  (1) a covering subset of the double slabs is chosen (no overlap is needed
      for evaluation, any cover of the domain will do: for the usual layout
      slabs 0, 2, 4, ... plus the last one if needed), and every point is
      binned to one slab of the cover and, inside it, to its HPS leaf box;
  (2) per slab of the cover, the local overlapping problem is solved on the
      skeleton against the kept factorization (Dirichlet data from uhat and
      the physical bc), and the leaf interiors are solved ONLY in the boxes
      that received points;
  (3) the points are evaluated by tensor-product Lagrange interpolation on
      the Chebyshev grid of their box.

Requirements: oms built with keepLU=True (otherwise the slabs are rebuilt on
demand, see oms._interp_solvers) and the hpsalt local solver.  Points are in
the global (reference) frame the slabs are defined in.  Points outside every
slab give NaN.
"""

from __future__ import annotations

import time

import numpy as np
import torch

import multislab.oms as oms_mod
from solver.hpsmultidomain.hpsmultidomain import hps_parallel_leaf_ops as leaf_ops

__all__ = ["interp", "covering_slabs", "bin_points"]

_EVAL_CHUNK = 1 << 14       # points per interpolation batch (x p^3 doubles)


# --------------------------------------------------------------------------- #
# (1) covering + binning
# --------------------------------------------------------------------------- #

def covering_slabs(slabList, tol=1e-12):
    """
    Indices of a minimal set of slabs whose x-extents cover the union of all
    slabs (greedy interval cover; slabs are stacked in x).
    """
    lo, hi = oms_mod._slab_bounds(slabList)
    xlo, xhi = lo[:, 0], hi[:, 0]
    scale = max(1.0, float(np.max(np.abs(lo))), float(np.max(np.abs(hi))))
    tol = tol * scale
    x, end = xlo.min(), xhi.max()
    cover = []
    while x < end - tol:
        cand = np.flatnonzero(xlo <= x + tol)
        if cand.size == 0:
            raise ValueError("slabs leave a gap at x = %g" % x)
        j = int(cand[np.argmax(xhi[cand])])
        if xhi[j] <= x + tol:
            raise ValueError("slabs leave a gap at x = %g" % x)
        cover.append(j)
        x = xhi[j]
    return sorted(cover)


def bin_points(pts, slabList, cover=None):
    """
    Owner slab of every point among `cover` (default: covering_slabs), the
    one whose centre is closest in x.  -1 = in no slab.
    """
    lo, hi = oms_mod._slab_bounds(slabList)
    pts = oms_mod._as_points(pts, lo.shape[1])
    if cover is None:
        cover = covering_slabs(slabList)
    return oms_mod._owners(pts, lo, hi, candidates=cover)


class _BoxLayout:
    """Leaf-box geometry of one hpsalt slab (in the solver's own frame)."""

    def __init__(self, hps):
        self.hps = hps
        self.n = np.asarray(hps.n.cpu().numpy() if torch.is_tensor(hps.n)
                            else hps.n).astype(np.int64)
        dom = hps.domain.cpu().numpy() if torch.is_tensor(hps.domain) \
            else np.asarray(hps.domain)
        self.lo = np.asarray(dom[:, 0], dtype=np.float64)
        self.h = 2.0 * np.asarray(hps.a, dtype=np.float64).reshape(-1) \
            * np.ones(len(self.n))
        p = np.asarray(hps.p).reshape(-1) * np.ones(len(self.n), dtype=np.int64)
        self.p = p.astype(np.int64)
        # tensor nodes of box 0, relative to its low corner, and the
        # permutation from the leaf ordering to C-order (x slowest)
        X0 = hps.grid_xx[0].cpu().numpy().astype(np.float64) - self.lo
        X0 = np.round(X0, 13)
        self.nodes = [np.unique(X0[:, d]) for d in range(X0.shape[1])]
        if any(len(nd) != pd for nd, pd in zip(self.nodes, self.p)):
            raise ValueError("leaf grid is not a p^d tensor grid")
        keys = tuple(X0[:, d] for d in reversed(range(X0.shape[1])))
        self.perm = np.lexsort(keys)
        self.w = [_bary_weights(nd) for nd in self.nodes]

    def box_of(self, q):
        """(leaf box index, box multi-index) of local points q (m, d)."""
        ijk = np.floor((q - self.lo) / self.h).astype(np.int64)
        ijk = np.clip(ijk, 0, self.n - 1)
        box = np.ravel_multi_index(tuple(ijk.T), tuple(self.n))
        return box, ijk


def _bary_weights(x):
    m = len(x)
    return 1.0 / np.prod(x[:, None] - x[None, :] + np.eye(m), axis=1)


def _lagrange(nodes, w, t):
    """(len(t), len(nodes)) Lagrange basis, l_i(t) = w_i prod_{j!=i}(t - x_j)."""
    m = len(nodes)
    D = np.repeat((t[:, None] - nodes[None, :])[:, None, :], m, axis=1)
    D[:, np.arange(m), np.arange(m)] = 1.0
    return np.prod(D, axis=2) * w


# --------------------------------------------------------------------------- #
# (2) skeleton -> leaf interiors, only in the selected boxes
# --------------------------------------------------------------------------- #

def _solve_boxes(st, u_i, u_b, boxes, body_load=None, offset=None, device=None):
    """
    Leaf solution of hpsalt interp state `st` in the leaf boxes `boxes`
    only: (len(boxes), p^d) values in the leaf ordering of grid_xx.
    Same arithmetic as HPS_Multidomain.solve, restricted to `boxes`.
    device: where the leaf solves run (default: the slab solver's device).
    """
    hps = st.hps
    device = torch.device(st.device if device is None else device)
    q = hps.q
    d = hps.d
    size_ext = 2*q[1] + 2*q[0] if d == 2 else \
        2*q[1]*q[2] + 2*q[0]*q[2] + 2*q[0]*q[1]

    dt = np.result_type(np.asarray(u_i).dtype, np.asarray(u_b).dtype, np.float64)
    tdt = torch.from_numpy(np.zeros(0, dtype=dt)).dtype
    uu = torch.zeros(st.n_active, 1, dtype=tdt)
    uu[torch.from_numpy(st.Ii), 0] = torch.from_numpy(np.asarray(u_i, dtype=dt))
    uu[torch.from_numpy(st.Ib), 0] = torch.from_numpy(np.asarray(u_b, dtype=dt))

    # all box-boundary values (cheap, |skeleton| sized), then keep the boxes
    nboxes = int(torch.prod(hps.n))
    bnd = torch.zeros(nboxes*size_ext, 1, dtype=tdt)
    bnd[hps.I_unique] = uu
    bnd[hps.I_copy2] = bnd[hps.I_copy1]
    bsel = torch.from_numpy(np.asarray(boxes, dtype=np.int64))
    data = bnd.reshape(nboxes, size_ext, 1)[bsel].to(device)
    xxloc = hps.grid_xx[bsel].to(device)

    ff = body_load
    if body_load is not None and offset is not None and np.any(offset):
        shift = torch.as_tensor(np.asarray(offset, dtype=np.float64))

        def ff(xx, _f=body_load, _s=shift):
            return _f(xx + _s.to(device=xx.device, dtype=xx.dtype))

    H = hps.H
    p = hps.p
    T = lambda a: torch.tensor(a).to(device)
    args = (p, d, xxloc, T(H.Nx), T(H.Nxc), T(H.JJ.Jx), T(H.JJ.Jc),
            T(H.JJ.Jxreorder), T(H.JJ.Jxunique), H.Ds.to(device),
            T(H.Interp_mat), T(H.Interp_mat_reverse), T(H.Interp_mat_unique),
            hps.pdo)

    nb = len(boxes)
    out = torch.zeros(nb, int(np.prod(p)), dtype=tdt)
    chunk = int(leaf_ops.get_DtN_chunksize(p, d, device, "solve"))
    for b1 in range(0, nb, chunk):
        b2 = min(nb, b1 + chunk)
        sol = leaf_ops.form_DtNs(*args, b1, b2, device, "solve", hps.interpolate,
                                 data, ff, None, None)
        out[b1:b2] = sol[..., 0].cpu()
    return out.numpy()


# --------------------------------------------------------------------------- #
# (3) interpolation in the boxes
# --------------------------------------------------------------------------- #

def _interp_in_boxes(layout, F, loc_box, q):
    """
    F       : (nsel, p^d) leaf values of the selected boxes (leaf ordering)
    loc_box : (m,) row of F holding each point's box
    q       : (m, d) points, relative to their box's low corner
    """
    pdims = tuple(int(x) for x in layout.p)
    F = F[:, layout.perm].reshape((F.shape[0],) + pdims)
    out = np.empty(q.shape[0], dtype=F.dtype)
    sub = "nijk,ni,nj,nk->n" if len(pdims) == 3 else "nij,ni,nj->n"
    for s in range(0, q.shape[0], _EVAL_CHUNK):
        sl = slice(s, s + _EVAL_CHUNK)
        B = [_lagrange(layout.nodes[d], layout.w[d], q[sl, d])
             for d in range(len(pdims))]
        out[sl] = np.einsum(sub, F[loc_box[sl]], *B, optimize=True)
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def interp(OMS, uhat, pts, bc=None, body_load=None, cover=None,
           refactor="auto", device=None, return_info=False, dbg=0):
    """
    Volume solution of OMS at `pts` (npts, ndim), from the interface solution
    `uhat` (length Ntot).  NaN for points in no slab.

    bc        : physical Dirichlet data; defaults to that of the most recent
                rhs (construct_Stot_and_rhstot / construct_rhstot).
    body_load : body load (callable on torch points, global frame); defaults
                to that of the most recent rhs.  A body load other than the
                one of the most recent rhs is reduced anew per slab.
    cover     : slab indices to evaluate with (default: covering_slabs).
    refactor  : as in oms.reconstruct ('auto' rebuilds slabs if not kept).
    device    : device for the leaf (box) solves, e.g. 'cpu' to keep them off
                the GPU.  Default: the device of the local solver.  The
                skeleton solve always uses the kept factorization, wherever
                it lives.
    return_info: also return a dict with owner slabs, box counts and timings.
    """
    if not OMS._built:
        raise RuntimeError("interp() called before construct_Stot_helper()")
    t_start = time.time()
    cache = OMS._rhs_cache
    bc = cache.bc if bc is None else bc
    if body_load is None:
        body_load, skel = cache.body_load, "kept"
    else:
        kept = cache.reduced_load is not None or body_load is cache.body_load
        skel = "kept" if kept else "reduce"

    uhat = np.asarray(oms_mod._host_ndarray(uhat))
    if uhat.ndim == 2 and uhat.shape[1] == 1:
        uhat = uhat[:, 0]
    if uhat.ndim != 1 or uhat.shape[0] != OMS.Ntot:
        raise ValueError("uhat must have length Ntot = %d, got shape %r"
                         % (OMS.Ntot, uhat.shape))

    lo, hi = oms_mod._slab_bounds(OMS.slabList)
    pts = oms_mod._as_points(pts, lo.shape[1])
    if cover is None:
        cover = covering_slabs(OMS.slabList)
    owner = oms_mod._owners(pts, lo, hi, candidates=cover)
    needed = np.unique(owner[owner >= 0]).tolist()

    out = np.full(pts.shape[0], np.nan, dtype=np.result_type(uhat.dtype, np.float64))
    info = dict(cover=list(cover), owner=owner, slabs=needed, boxes={},
                t_skeleton=0.0, t_leaf=0.0, t_interp=0.0)
    layout = None
    for i, solver in OMS._interp_solvers(needed, refactor, dbg):
        st = OMS._interp_state_of(solver)
        if not hasattr(st, "hps"):
            raise NotImplementedError("interpHPSSlabs needs the hpsalt local solver")
        if layout is None or layout.hps is not st.hps:
            layout = _BoxLayout(st.hps)
        offset = OMS._slab_offset(i)
        I = np.flatnonzero(owner == i)
        q = pts[I] if offset is None else pts[I] - offset

        # (1) bin into leaf boxes
        box, ijk = layout.box_of(q)
        boxes, loc_box = np.unique(box, return_inverse=True)

        # (2) local skeleton solve, then leaf solves in the selected boxes
        t0 = time.time()
        if skel == "kept":
            load = getattr(OMS._slab_info[i], "load", None)
        else:
            load = oms_mod._slab_load(solver, i, body_load, None, offset)
        u_i, u_b = OMS._local_skeleton(solver, i, uhat, bc, load)
        t1 = time.time()
        F = _solve_boxes(st, u_i, u_b, boxes, body_load=body_load, offset=offset,
                         device=device)
        t2 = time.time()

        # (3) interpolate
        vals = _interp_in_boxes(layout, F, loc_box, q - layout.lo - ijk*layout.h)
        if not np.can_cast(vals.dtype, out.dtype, "same_kind"):
            out = out.astype(np.result_type(out, vals))
        out[I] = vals
        t3 = time.time()

        info["boxes"][i] = len(boxes)
        info["t_skeleton"] += t1 - t0
        info["t_leaf"] += t2 - t1
        info["t_interp"] += t3 - t2
        if dbg > 1:
            print("interpHPSSlabs: slab %d, %d pts, %d / %d boxes, "
                  "skel %.2fs leaf %.2fs interp %.2fs"
                  % (i, len(I), len(boxes), int(np.prod(layout.n)),
                     t1 - t0, t2 - t1, t3 - t2))
        del solver, st
    info["t_total"] = time.time() - t_start
    if dbg > 0:
        print("interpHPSSlabs: %d pts, %d of %d slabs (cover %d), %d boxes, %.2fs"
              % (pts.shape[0], len(needed), len(OMS.slabList), len(cover),
                 sum(info["boxes"].values()), info["t_total"]))
    return (out, info) if return_info else out
