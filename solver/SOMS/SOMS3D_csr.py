
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import numpy.polynomial.chebyshev as chebpoly


# ---------------------------------------------------------------------------
# Cheb differentiation matrix
# ---------------------------------------------------------------------------

def _cheb_diff(p_minus_1):
    """Chebyshev differentiation matrix on `p_minus_1 + 1` Cheb nodes on [-1, 1]."""
    n = p_minus_1
    if n == 0:
        return np.array([[0.0]]), np.array([1.0])
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.ones(n + 1); c[0] = 2.0; c[-1] = 2.0
    c *= (-1.0) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))
    D -= np.diag(np.sum(D, axis=1))
    return D, x


def _cheb_1d(p, scl):
    """
    p Cheb-with-endpoints nodes on [0, scl] (in increasing order) and
    associated differentiation matrix.
    """
    D, pts = _cheb_diff(p - 1)
    D = -2 * D / scl
    pts = ((pts[::-1] + 1) / 2) * scl
    return D, pts


def joined_modes(p):
    """
    Number m of Legendre modes fitted along the long (merged) direction of a
    domino, from the 2p Gauss-Legendre values of its two face panels:

        m = floor(sqrt(2) * p), minus 1 if even   (so m is odd)

    sqrt(2)*p is the stability limit of that fit: each panel's Gauss nodes
    cluster towards the panel's own ends, so near the domino's outer ends the
    stacked nodes have only 1/sqrt(2) of the density a single polynomial on
    the whole edge needs.  Up to m ~ sqrt(2) p the (weighted) least-squares
    fit is O(1)-conditioned; beyond it the amplification grows like
    (3 + 2 sqrt(2))^p.  m odd <=> the domino grid has a node on the centerline
    (see _joined_cheb_1d).
    """
    m = int(np.floor(np.sqrt(2.0) * p))
    if m % 2 == 0:
        m -= 1
    return max(m, 1)


def _joined_cheb_1d(p, scl):
    """
    Long-direction Cheb-with-endpoints grid of a domino, spanning [0, 2*scl]:
    m = joined_modes(p) interior nodes plus the two endpoints, i.e.
    Chebyshev order m + 1 (even) and pj = m + 2 points (odd), so the
    centerline scl is a node.  The grid holds polynomials of degree m + 1, so
    the m-mode fit of _legstack_to_chebjoinedfull_1d is represented exactly.
    Returns (D, pts, pj).
    """
    pjm1 = joined_modes(p) + 1      # even Chebyshev order -> centre node
    pj = pjm1 + 1
    D, pts = _cheb_diff(pjm1)
    pts = (1 + pts[::-1]) * scl     # maps to [0, 2*scl]
    D = -D / scl
    return D, pts, pj


def _legendre_1d(p, scl):
    """p open Gauss-Legendre nodes and weights on (0, scl), increasing order."""
    pts, wts = np.polynomial.legendre.leggauss(p)
    pts = (pts + 1) / 2 * scl
    wts = wts * scl / 2
    return pts, wts


def _svd_interp(E_src, E_tgt):
    """E_tgt @ pinv(E_src) via truncated SVD."""
    U, s, V = np.linalg.svd(E_src, full_matrices=False)
    k = np.sum(s > 1e-15 * s[0])
    Uk, Vk, sk = U[:, :k], V[:k, :].T, s[:k]
    return (E_tgt @ Vk) @ np.diag(sk ** -1) @ Uk.T


# ---------------------------------------------------------------------------
# Domino grids:  p_cheb = p + p_cheb_const across the merge, n_long = the odd
# integer nearest p_factor * p_cheb along it (odd -> the interface is a grid
# plane).  p_cheb_const = 0, p_factor = sqrt(2) is the original SOMS3D grid;
# the default is p_cheb_const = P_CHEB_CONST = 2.
# ---------------------------------------------------------------------------

P_FACTOR = np.sqrt(2.0)
P_CHEB_CONST = 2


def grid_counts(p, p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR):
    """(p_cheb, n_long) for p Gauss nodes per face direction."""
    pc = p + p_cheb_const
    nl = max(2 * int(np.round((p_factor * pc - 1) / 2)) + 1, 3)
    return pc, nl


def _short_grid(p, scl, p_cheb_const=P_CHEB_CONST):
    """Cross-merge grid: p + p_cheb_const Cheb-with-endpoints nodes on [0, scl]."""
    return _cheb_1d(p + p_cheb_const, scl)


def _long_grid(p, scl, p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR):
    """Merged-direction grid on [0, 2 scl]: n_long nodes (odd, centre node).
    Returns (D, pts, n_long)."""
    nl = grid_counts(p, p_cheb_const, p_factor)[1]
    D, pts = _cheb_1d(nl, 2 * scl)
    return D, pts, nl


def _cheb_nodes_interp(nodes, L, t):
    """Values at the 1D Cheb-with-endpoints nodes `nodes` of [0, L] -> values at t
    (degree len(nodes) - 1 interpolant).  Shape (len(t), len(nodes))."""
    n = len(nodes)
    return _svd_interp(chebpoly.chebvander(2 * np.asarray(nodes) / L - 1, n - 1),
                       chebpoly.chebvander(2 * np.asarray(t) / L - 1, n - 1))


def _cheb_to_gauss_1d(p, scl, p_cheb_const=P_CHEB_CONST):
    """p + p_cheb_const Cheb values on [0, scl] -> p Gauss values on (0, scl)."""
    return _cheb_nodes_interp(_short_grid(p, scl, p_cheb_const)[1], scl,
                              _legendre_1d(p, scl)[0])


def _deriv_row(nodes, x0, lo, hi):
    """Row d with d @ v = derivative at x0 of the degree len(nodes) - 1
    interpolant of the values v at `nodes` (all in [lo, hi])."""
    n = len(nodes)
    t = 2 * (np.asarray(nodes) - lo) / (hi - lo) - 1
    coef = np.linalg.solve(chebpoly.chebvander(t, n - 1), np.eye(n))   # (n modes, n values)
    te = 2 * (x0 - lo) / (hi - lo) - 1
    return chebpoly.chebval(te, chebpoly.chebder(coef, axis=0)) * 2 / (hi - lo)


def boundary_lift(XY, nodes, XYu, ps, scls, weighted=True, tol=1e-10,
                  edge_deriv=True):
    """
    Domino lift  B = E^+  (rows: the boundary grid nodes `nodes`, in that order;
    columns: the Gauss face DOFs XYu of the surrounding faces).

    E maps the Chebyshev values on the whole boundary surface of the domino
    (edges and corners shared between faces) to the Gauss nodes XYu: each
    Gauss node lies on one face plane and is evaluated from the tensor
    Chebyshev interpolant on that face.  E^+ is the least-squares inverse,
    Gauss weighted (face quadrature weights) when weighted=True; where E is
    rank deficient (p_cheb_const > 0) it is the minimum-norm solution.

    edge_deriv=True removes that null space: for every face and every
    in-face axis a with more Chebyshev than Gauss nodes, rows are added that
    match, at each Chebyshev node of the two edges a = 0 and a = lim[a], the
    in-plane edge-normal derivative d/da of the face's Chebyshev interpolant
    to that of the Gauss data (degree p - 1 interpolant of the panel next to
    the edge, mapped along the edge to its Chebyshev nodes by _lift_1d).  This
    makes the system full rank when the surplus n_cheb - n_gauss <= 2 per axis;
    larger surpluses raise a ValueError.  The derivative rows are scaled by
    h_a / n_a^2 (and the face's mean sqrt Gauss weight when weighted), so they
    are of the size of the value rows.  The lift is
        B = [sw E; D_cheb]^+ [diag(sw); D_gauss].

    Returns B, and info (rank, nullity, cond of the nonzero part).
    """
    Xb = XY[nodes]
    lim = XY.max(axis=0)
    E = np.zeros((XYu.shape[0], len(nodes)))
    filled = np.zeros(XYu.shape[0], dtype=bool)
    faces = []
    for f in range(3):
        a, b = [ax for ax in range(3) if ax != f]
        for val in (0.0, lim[f]):
            rows = np.where(np.abs(XYu[:, f] - val) < tol)[0]
            cols = np.where(np.abs(Xb[:, f] - val) < tol)[0]
            if len(rows) == 0:
                continue
            ua = np.unique(np.round(Xb[cols, a], 12)); ub = np.unique(np.round(Xb[cols, b], 12))
            ia = np.searchsorted(ua, np.round(Xb[cols, a], 12))
            ib = np.searchsorted(ub, np.round(Xb[cols, b], 12))
            assert len(ua) * len(ub) == len(cols), "face nodes are not a tensor grid"
            Wa = _cheb_nodes_interp(ua, lim[a], XYu[rows, a])
            Wb = _cheb_nodes_interp(ub, lim[b], XYu[rows, b])
            E[np.ix_(rows, cols)] = Wa[:, ia] * Wb[:, ib]
            filled[rows] = True
            faces.append((a, b, rows, cols, ua, ub, ia, ib))
    assert filled.all(), "a Gauss node lies on no domino face"

    if weighted:
        w = np.ones(XYu.shape[0])
        for ax in range(3):
            leg, wl = _legendre_1d(ps[ax], scls[ax])
            c = XYu[:, ax]
            on_face = (np.abs(c) < tol) | (np.abs(c - lim[ax]) < tol)
            r = np.mod(c, scls[ax])                       # position within its panel
            k = np.argmin(np.abs(r[:, None] - leg[None, :]), axis=1)
            w = np.where(on_face, w, w * wl[k])
        sw = np.sqrt(w)
    else:
        sw = np.ones(XYu.shape[0])

    A = sw[:, None] * E                    # unknowns -> rows
    R = np.diag(sw)                        # Gauss data -> rows
    if edge_deriv:
        Dc_all, Dg_all = [], []
        for (a0, b0, rows, cols, ua0, ub0, ia0, ib0) in faces:
            for (a, b, ua, ub, ia, ib) in ((a0, b0, ua0, ub0, ia0, ib0),
                                           (b0, a0, ub0, ua0, ib0, ia0)):
                ga = np.unique(np.round(XYu[rows, a], 12)); gb = np.unique(np.round(XYu[rows, b], 12))
                ja = np.searchsorted(ga, np.round(XYu[rows, a], 12))
                jb = np.searchsorted(gb, np.round(XYu[rows, b], 12))
                surplus = len(ua) - len(ga)
                if surplus <= 0:
                    continue
                if surplus > 2:
                    raise ValueError(f"edge_deriv: {len(ua)} Chebyshev vs {len(ga)} Gauss "
                                     f"nodes along an axis (surplus {surplus} > 2)")
                legb, wlb = _legendre_1d(ps[b], scls[b])
                kb = np.argmin(np.abs(np.mod(gb, scls[b])[:, None] - legb[None, :]), axis=1)
                Tb = _lift_1d(ub, lim[b], gb, wlb[kb], weighted)          # (n_ub, n_gb)
                mu = scls[a] / len(ga) ** 2
                if weighted:
                    mu *= np.mean(sw[rows])
                for e in (0.0, lim[a]):
                    dc = _deriv_row(ua, e, 0.0, lim[a])                   # Cheb, (n_ua,)
                    lo, hi = (0.0, scls[a]) if e == 0.0 else (lim[a] - scls[a], lim[a])
                    pan = (ga >= lo - tol) & (ga <= hi + tol)             # panel next to the edge
                    dg = np.zeros(len(ga))
                    dg[pan] = _deriv_row(ga[pan], e, lo, hi)
                    Dc = np.zeros((len(ub), len(nodes)))
                    Dc[ib, cols] = mu * dc[ia]
                    Dg = np.zeros((len(ub), XYu.shape[0]))
                    Dg[:, rows] = mu * Tb[:, jb] * dg[ja][None, :]
                    Dc_all.append(Dc); Dg_all.append(Dg)
        if Dc_all:
            A = np.vstack([A] + Dc_all)
            R = np.vstack([R] + Dg_all)

    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    keep = sv > 1e-12 * sv[0]
    B = (Vt[keep].T / sv[keep]) @ (U[:, keep].T @ R)
    info = {'rank': int(keep.sum()), 'nullity': int(len(nodes) - keep.sum()),
            'cond': float(sv[0] / sv[keep][-1]), 'shape_E': A.shape}
    return B, info


def _lift_1d(cheb_nodes, L, g_pts, g_wts, weighted):
    """1D map from Gauss values at g_pts to the Cheb-with-endpoints nodes of
    [0, L] (shape (n_c, n_g)):
      n_g >= n_c : least-squares inverse of Chebyshev evaluation (degree
                   n_c - 1 fitted to the n_g values), Gauss weighted if asked;
      n_g <  n_c : degree n_g - 1 interpolant of the Gauss values, evaluated
                   (extrapolated) on the Chebyshev nodes (HPS-style)."""
    n_c, n_g = len(cheb_nodes), len(g_pts)
    if n_g >= n_c:
        Ev = _cheb_nodes_interp(cheb_nodes, L, g_pts)                 # (n_g, n_c)
        sw = np.sqrt(g_wts) if weighted else np.ones(n_g)
        return np.linalg.pinv(sw[:, None] * Ev) * sw[None, :]
    tg = 2 * np.asarray(g_pts) / L - 1
    tc = 2 * np.asarray(cheb_nodes) / L - 1
    return _svd_interp(chebpoly.chebvander(tg, n_g - 1), chebpoly.chebvander(tc, n_g - 1))


def face_avg_lift(XY, nodes, XYu, ps, scls, weighted=True, tol=1e-10):
    """
    HPS-style domino lift (face_avg=True): every face of the domino is lifted
    on its own from its Gauss data by a tensor product of 1D maps (_lift_1d:
    degree p - 1 interpolation along axes with p Gauss values, least-squares
    inverse along the long axis with 2p Gauss values), and boundary nodes
    shared by several faces (edges: 2, corners: 3) get the arithmetic mean of
    the faces' values, as in hpsmultidomain (HPS_Disc._get_interp_mat).

    Rows: the boundary grid nodes `nodes` (in that order); columns: XYu.
    """
    Xb = XY[nodes]
    lim = XY.max(axis=0)
    B = np.zeros((len(nodes), XYu.shape[0]))
    cnt = np.zeros(len(nodes))
    for f in range(3):
        a, b = [ax for ax in range(3) if ax != f]
        for val in (0.0, lim[f]):
            rows = np.where(np.abs(XYu[:, f] - val) < tol)[0]           # Gauss nodes of the face
            cols = np.where(np.abs(Xb[:, f] - val) < tol)[0]            # Chebyshev nodes of the face
            if len(rows) == 0:
                continue
            ua = np.unique(np.round(Xb[cols, a], 12)); ub = np.unique(np.round(Xb[cols, b], 12))
            ia = np.searchsorted(ua, np.round(Xb[cols, a], 12))
            ib = np.searchsorted(ub, np.round(Xb[cols, b], 12))
            ga = np.unique(np.round(XYu[rows, a], 12)); gb = np.unique(np.round(XYu[rows, b], 12))
            ja = np.searchsorted(ga, np.round(XYu[rows, a], 12))
            jb = np.searchsorted(gb, np.round(XYu[rows, b], 12))
            assert len(ga) * len(gb) == len(rows), "face Gauss nodes are not a tensor grid"

            def wts(g, ax):
                leg, wl = _legendre_1d(ps[ax], scls[ax])
                k = np.argmin(np.abs(np.mod(g, scls[ax])[:, None] - leg[None, :]), axis=1)
                return wl[k]
            Ma = _lift_1d(ua, lim[a], ga, wts(ga, a), weighted)          # (n_ua, n_ga)
            Mb = _lift_1d(ub, lim[b], gb, wts(gb, b), weighted)
            B[np.ix_(cols, rows)] += Ma[ia][:, ja] * Mb[ib][:, jb]
            cnt[cols] += 1
    assert np.all(cnt > 0), "a boundary node lies on no face"
    B /= cnt[:, None]
    info = {'rank': -1, 'nullity': -1, 'cond': float('nan'),
            'shape_E': (XYu.shape[0], len(nodes)), 'method': 'face_avg'}
    return B, info


# ---------------------------------------------------------------------------
# 1D Leg <-> Cheb-full interpolators (basis dim = p)   [legacy, not used by
# the E^+ lift; kept for reference]
# ---------------------------------------------------------------------------

def _leg_to_chebfull_1d(p, scl):
    """
    Map p Legendre on (0, scl) -> p Cheb-with-endpoints on [0, scl].
    Shape: (p, p). Exact for polynomials of degree p-1.
    """
    leg_pts = _legendre_1d(p, scl)[0]    # length p
    cheb_pts = _cheb_1d(p, scl)[1]       # length p
    nbasis = p
    leg_ref = 2 * leg_pts / scl - 1
    cheb_ref = 2 * cheb_pts / scl - 1
    V_src = chebpoly.chebvander(leg_ref, nbasis - 1)    # (p, p)
    V_tgt = chebpoly.chebvander(cheb_ref, nbasis - 1)   # (p, p)
    return _svd_interp(V_src, V_tgt)


def _chebfull_to_leg_1d(p, scl):
    """
    Map p Cheb-with-endpoints on [0, scl] -> p Legendre on (0, scl).
    Shape: (p, p). Exact for polynomials of degree p-1.
    """
    cheb_pts = _cheb_1d(p, scl)[1]
    leg_pts = _legendre_1d(p, scl)[0]
    nbasis = p
    cheb_ref = 2 * cheb_pts / scl - 1
    leg_ref = 2 * leg_pts / scl - 1
    V_src = chebpoly.chebvander(cheb_ref, nbasis - 1)
    V_tgt = chebpoly.chebvander(leg_ref, nbasis - 1)
    return _svd_interp(V_src, V_tgt)


def _orthonormal_legvander(t, m):
    """Legendre Vandermonde on [-1, 1], degrees 0..m-1, orthonormal in L2."""
    return np.polynomial.legendre.legvander(t, m - 1) * \
        np.sqrt((2 * np.arange(m) + 1) / 2.0)


def _legstack_to_chebjoinedfull_1d(p, scl):
    """
    Map stacked Legendre (length 2p: the Gauss nodes of the two face panels
    (0, scl) and (scl, 2*scl)) -> joined Cheb-with-endpoints (length pj, on
    [0, 2*scl]).  Shape: (pj, 2p); columns in panel order [panel 0, panel 1].

    Weighted least-squares fit with m = joined_modes(p) Legendre modes (a
    discrete L2 projection over the whole edge, Gauss weights of both panels),
    evaluated on the joined grid.  Exact for polynomials of degree m - 1.
    With orthonormal Legendre modes the weighted Gram matrix is the identity
    for m <= p and stays close to it up to m ~ sqrt(2) p, so the fit is
    O(1)-conditioned.  (Exact interpolation through all 2p nodes, i.e.
    m = 2p, amplifies by ~(3 + 2 sqrt(2))^p.)
    """
    leg, w = _legendre_1d(p, scl)
    leg2 = np.concatenate([leg, scl + leg])                # length 2p
    sw = np.sqrt(np.concatenate([w, w]))
    _, cj_full, pj = _joined_cheb_1d(p, scl)               # length pj
    m = joined_modes(p)
    A = sw[:, None] * _orthonormal_legvander(leg2 / scl - 1, m)    # (2p, m)
    V_tgt = _orthonormal_legvander(cj_full / scl - 1, m)           # (pj, m)
    # pinv(A) via QR (A has full column rank, cond ~ 1)
    Q, R = np.linalg.qr(A)
    return (V_tgt @ np.linalg.solve(R, Q.T)) * sw[None, :]


def interp_ops(px, py, pz, scl_x, scl_y, scl_z):
    """All 1D interpolation operators packaged."""
    ops = {}
    for axis, p, scl in [('x', px, scl_x), ('y', py, scl_y), ('z', pz, scl_z)]:
        ops[f'L2C_{axis}'] = _leg_to_chebfull_1d(p, scl)
        ops[f'C2L_{axis}'] = _chebfull_to_leg_1d(p, scl)
        ops[f'LS2CJ_{axis}'] = _legstack_to_chebjoinedfull_1d(p, scl)
    return ops


# ---------------------------------------------------------------------------
# Merged-box operator and disjoint face partition
# ---------------------------------------------------------------------------

def L_op(dir, px, py, pz, scl_x, scl_y, scl_z, coeffs, p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR):
    """
    Build the merged-box operator and a disjoint partition of its boundary
    Ib_dir into 6 face-blocks.

    The PDE operator is the general 2nd-order non-divergence form

        L = sum_{i,j} c_{ij}(x) d_i d_j  +  sum_i c_i(x) d_i  +  c(x) I

    with axis indices i,j in {x, y, z}.

    `coeffs` is a dict with keys
        'c11','c12','c13','c21','c22','c23','c31','c32','c33',
        'c1','c2','c3', 'c'
    Each entry is either a Python scalar (constant coefficient) or a 1D numpy
    array of length njx*njy*njz giving the coefficient at every merged-box
    collocation node (in the natural XY ordering produced inside this function).

    For backward compatibility, Helmholtz (-Delta - k^2) u = 0 corresponds to
        c11 = c22 = c33 = -1,   c = -k^2,   all other coefficients zero.

    Disjoint face-partition convention (each Ib_dir node assigned to exactly
    one face):
      Left  (x = 0)     gets ALL nodes with x = 0
      Right (x = xlim)  gets ALL nodes with x = xlim (excluding x=0 by def)
      Front (y = 0)     gets nodes with y = 0   AND  0 < x < xlim
      Back  (y = ylim)  gets nodes with y = ylim AND  0 < x < xlim
      Down  (z = 0)     gets nodes with z = 0   AND  0 < x < xlim AND 0 < y < ylim
      Up    (z = zlim)  gets nodes with z = zlim AND  0 < x < xlim AND 0 < y < ylim
    """
    c, f = p_cheb_const, p_factor
    Dx, xpts = _short_grid(px, scl_x, c)
    Dy, ypts = _short_grid(py, scl_y, c)
    Dz, zpts = _short_grid(pz, scl_z, c)

    Dx2, xpts2, pj_x = _long_grid(px, scl_x, c, f)
    Dy2, ypts2, pj_y = _long_grid(py, scl_y, c, f)
    Dz2, zpts2, pj_z = _long_grid(pz, scl_z, c, f)

    if dir == 0:
        Dx = Dx2;   xj = xpts2;   xlim, ylim, zlim = 2 * scl_x, scl_y, scl_z
        yj, zj = ypts, zpts
        xc = scl_x
    elif dir == 1:
        Dy = Dy2;   yj = ypts2;   xlim, ylim, zlim = scl_x, 2 * scl_y, scl_z
        xj, zj = xpts, zpts
        xc = scl_y
    else:
        Dz = Dz2;   zj = zpts2;   xlim, ylim, zlim = scl_x, scl_y, 2 * scl_z
        xj, yj = xpts, ypts
        xc = scl_z

    njx, njy, njz = len(xj), len(yj), len(zj)
    ones_x, ones_y, ones_z = np.ones(njx), np.ones(njy), np.ones(njz)

    XY = np.column_stack([
        np.kron(np.kron(xj, ones_y), ones_z),
        np.kron(np.kron(ones_x, yj), ones_z),
        np.kron(np.kron(ones_x, ones_y), zj),
    ])
    x, y, z = XY[:, 0], XY[:, 1], XY[:, 2]

    on_xlo = np.abs(x) < 1e-10
    on_xhi = np.abs(x - xlim) < 1e-10
    on_ylo = np.abs(y) < 1e-10
    on_yhi = np.abs(y - ylim) < 1e-10
    on_zlo = np.abs(z) < 1e-10
    on_zhi = np.abs(z - zlim) < 1e-10

    Ii_dir = np.where(~(on_xlo | on_xhi | on_ylo | on_yhi | on_zlo | on_zhi))[0]
    Ib_dir = np.where(on_xlo | on_xhi | on_ylo | on_yhi | on_zlo | on_zhi)[0]

    is_left_full  = on_xlo
    is_right_full = on_xhi & ~is_left_full
    is_front_full = on_ylo & ~is_left_full & ~is_right_full
    is_back_full  = on_yhi & ~is_left_full & ~is_right_full
    is_down_full  = on_zlo & ~is_left_full & ~is_right_full & ~is_front_full & ~is_back_full
    is_up_full    = on_zhi & ~is_left_full & ~is_right_full & ~is_front_full & ~is_back_full

    in_Ib = lambda flag: np.where(flag[Ib_dir])[0]

    Il_dir = in_Ib(is_left_full)
    Ir_dir = in_Ib(is_right_full)
    If_dir = in_Ib(is_front_full)
    Ibk_dir = in_Ib(is_back_full)
    Id_dir = in_Ib(is_down_full)
    Iu_dir = in_Ib(is_up_full)

    total = len(Il_dir) + len(Ir_dir) + len(If_dir) + len(Ibk_dir) + len(Id_dir) + len(Iu_dir)
    assert total == len(Ib_dir), \
        f"L_op({dir}): partition leaks ({total} != {len(Ib_dir)})"

    Ic_dir = np.where(np.abs(XY[Ii_dir, dir] - xc) < 1e-10)[0]

    on_center = np.abs(XY[:, dir] - xc) < 1e-10
    Ic_edge = np.where(on_center[Ib_dir])[0]

    Ibox = np.concatenate([Il_dir, If_dir, Id_dir, Iu_dir, Ibk_dir, Ir_dir])
    face_lengths = [len(Il_dir), len(If_dir), len(Id_dir), len(Iu_dir), len(Ibk_dir), len(Ir_dir)]
    cumlen = np.concatenate([[0], np.cumsum(face_lengths)])
    Ijl, Ijf, Ijd, Iju, Ijb, Ijr = [np.arange(cumlen[i], cumlen[i + 1]) for i in range(6)]

    # ----- General-coefficient operator assembly -----
    # 3D first-derivative operators (full N x N where N = njx*njy*njz)
    Ix, Iy, Iz = np.eye(njx), np.eye(njy), np.eye(njz)
    Dx_3d = np.kron(np.kron(Dx, Iy), Iz)
    Dy_3d = np.kron(np.kron(Ix, Dy), Iz)
    Dz_3d = np.kron(np.kron(Ix, Iy), Dz)
    N = njx * njy * njz

    def _broadcast(coef_value):
        """Return a length-N array regardless of whether coef_value is a scalar or array."""
        if np.isscalar(coef_value):
            return np.full(N, float(coef_value))
        arr = np.asarray(coef_value, dtype=float)
        assert arr.shape == (N,), \
            f"coefficient array shape {arr.shape} != expected ({N},)"
        return arr

    # Accumulate L in place: for each nonzero coefficient, add diag(c) @ D
    L = np.zeros((N, N))

    # First-order terms
    for key, D_3d in [('c1', Dx_3d), ('c2', Dy_3d), ('c3', Dz_3d)]:
        if key in coeffs:
            c = _broadcast(coeffs[key])
            if not np.all(c == 0.0):
                L += c[:, None] * D_3d   # diag(c) @ D == elementwise scale of rows

    # Second-order terms (9 pairs).
    # We build mixed derivatives Dij = Di @ Dj as needed.
    second_pairs = [
        ('c11', Dx_3d, Dx_3d),
        ('c12', Dx_3d, Dy_3d),
        ('c13', Dx_3d, Dz_3d),
        ('c21', Dy_3d, Dx_3d),
        ('c22', Dy_3d, Dy_3d),
        ('c23', Dy_3d, Dz_3d),
        ('c31', Dz_3d, Dx_3d),
        ('c32', Dz_3d, Dy_3d),
        ('c33', Dz_3d, Dz_3d),
    ]
    for key, Di, Dj in second_pairs:
        if key in coeffs:
            c = _broadcast(coeffs[key])
            if not np.all(c == 0.0):
                Dij = Di @ Dj
                L += c[:, None] * Dij

    # Zero-order term
    if 'c' in coeffs:
        c0 = _broadcast(coeffs['c'])
        if not np.all(c0 == 0.0):
            # diag(c0) added to L
            idx = np.arange(N)
            L[idx, idx] += c0

    return {
        'L': L, 'XY': XY, 'Ii_dir': Ii_dir, 'Ib_dir': Ib_dir,
        'Ibox': Ibox, 'Ic_dir': Ic_dir, 'Ic_edge': Ic_edge,
        'Ijl': Ijl, 'Ijf': Ijf, 'Ijd': Ijd, 'Iju': Iju, 'Ijb': Ijb, 'Ijr': Ijr,
        'Il_dir': Il_dir, 'Ir_dir': Ir_dir, 'If_dir': If_dir, 'Ibk_dir': Ibk_dir,
        'Id_dir': Id_dir, 'Iu_dir': Iu_dir,
        'pj_x': pj_x, 'pj_y': pj_y, 'pj_z': pj_z,
        'njx': njx, 'njy': njy, 'njz': njz,
        'xlim': xlim, 'ylim': ylim, 'zlim': zlim, 'xc': xc,
    }


# ---------------------------------------------------------------------------
# Per-direction precomputation: geometry, differential operators, lift / project.
# These depend ONLY on dir, p*, scl* — NOT on PDE coefficients. Compute once
# per direction, reuse for every interior centerline face of that direction.
# ---------------------------------------------------------------------------

def precompute_geometry(dir, px, py, pz, scl_x, scl_y, scl_z, p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR):
    """
    Build the merged-box collocation grid in local coords and the disjoint
    boundary face partition. Returns a tuple of pure-geometry arrays.
    """
    # Call L_op with all-zero coeffs just to recover all the index sets and XY.
    # (Cheaper than duplicating the partition logic.)
    info = L_op(dir, px, py, pz, scl_x, scl_y, scl_z, {}, p_cheb_const, p_factor)
    XY = info['XY']
    Ii_dir = info['Ii_dir']
    Ib_dir = info['Ib_dir']
    Ibox = info['Ibox']
    Ic_dir = info['Ic_dir']
    Ic_edge = info['Ic_edge']

    Ibox_inv = np.empty(len(Ibox), dtype=np.int64)
    Ibox_inv[Ibox] = np.arange(len(Ibox))

    cl_xy_idx, cl_source_flag, cl_source_pos = _build_centerline_map(
        dir, XY, info, Ic_dir, Ic_edge
    )

    return (XY, Ii_dir, Ib_dir, Ibox, Ibox_inv,
            Ic_dir, Ic_edge,
            cl_xy_idx, cl_source_flag, cl_source_pos,
            info['Il_dir'], info['If_dir'], info['Id_dir'],
            info['Iu_dir'], info['Ibk_dir'], info['Ir_dir'],
            info['Ijl'], info['Ijf'], info['Ijd'],
            info['Iju'], info['Ijb'], info['Ijr'],
            info['pj_x'], info['pj_y'], info['pj_z'])


def precompute_diffops(dir, px, py, pz, scl_x, scl_y, scl_z, coeffs=None,
                       p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR):
    """
    Build the 3D first-derivative operators Dx_3d, Dy_3d, Dz_3d and only the
    mixed second-derivative operators Dij[i][j] = D_i @ D_j that the user's
    `coeffs` dict requires (lazy construction).

    If `coeffs` is None, all 9 Dij entries are built (legacy behaviour).
    Otherwise, only entries (i, j) corresponding to keys 'c{i+1}{j+1}' that
    appear in coeffs (with a non-zero value or a callable) are constructed;
    other slots remain None.

    Returns (Dx_3d, Dy_3d, Dz_3d, Dij) where Dij is a 3x3 list (entries may be None).
    """
    c, f = p_cheb_const, p_factor
    Dx, _ = _short_grid(px, scl_x, c)
    Dy, _ = _short_grid(py, scl_y, c)
    Dz, _ = _short_grid(pz, scl_z, c)
    Dx2, _, _ = _long_grid(px, scl_x, c, f)
    Dy2, _, _ = _long_grid(py, scl_y, c, f)
    Dz2, _, _ = _long_grid(pz, scl_z, c, f)

    if dir == 0:
        Dx = Dx2
    elif dir == 1:
        Dy = Dy2
    else:
        Dz = Dz2

    njx = Dx.shape[0]; njy = Dy.shape[0]; njz = Dz.shape[0]
    Ix = np.eye(njx); Iy = np.eye(njy); Iz = np.eye(njz)
    Dx_3d = np.kron(np.kron(Dx, Iy), Iz)
    Dy_3d = np.kron(np.kron(Ix, Dy), Iz)
    Dz_3d = np.kron(np.kron(Ix, Iy), Dz)

    D = [Dx_3d, Dy_3d, Dz_3d]

    # Determine which (i, j) slots are needed
    if coeffs is None:
        needed = [(i, j) for i in range(3) for j in range(3)]
    else:
        needed = []
        for i in range(3):
            for j in range(3):
                key = f'c{i+1}{j+1}'
                if key in coeffs:
                    v = coeffs[key]
                    # Build unless it's a scalar 0; callables and non-zero scalars need it.
                    if callable(v) or v != 0.0:
                        needed.append((i, j))

    Dij = [[None, None, None], [None, None, None], [None, None, None]]
    for (i, j) in needed:
        Dij[i][j] = D[i] @ D[j]

    # Preallocated scratch buffers for local_S_fast:
    #   L_buf: per-face L matrix (zeroed at start of each local_S_fast call)
    #   tmp_buf: per-term `c[:, None] * D_term` accumulator
    N = njx * njy * njz
    L_buf = np.empty((N, N))
    tmp_buf = np.empty((N, N))

    return Dx_3d, Dy_3d, Dz_3d, Dij, L_buf, tmp_buf


def precompute_local_S_ops(dir, geom, px, py, pz, scl_x, scl_y, scl_z,
                           p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR, weighted=True,
                           face_avg=False, edge_deriv=True):
    """
    The lifting matrix C_dir = E^+ (Legendre face DOFs of the surrounding faces
    -> Chebyshev values on the merged-box boundary, rows in Ibox order; see
    boundary_lift) and the centerline output map P_out (p_cheb^2 Chebyshev ->
    p^2 Gauss on the interface).  Also returns the surrounding-face Legendre
    coordinates XYu, and the rank information of E in ops_info.
    """
    (XY, Ii_dir, Ib_dir, Ibox, Ibox_inv, *_) = geom
    XYu = XYU(dir, px, py, pz, scl_x, scl_y, scl_z)[0]
    if face_avg and edge_deriv:
        raise ValueError("edge_deriv applies to the joint lift (face_avg=False) only")
    if face_avg:
        C_dir, info = face_avg_lift(XY, Ib_dir[Ibox], XYu, (px, py, pz),
                                    (scl_x, scl_y, scl_z), weighted)
    else:
        C_dir, info = boundary_lift(XY, Ib_dir[Ibox], XYu, (px, py, pz),
                                    (scl_x, scl_y, scl_z), weighted, edge_deriv=edge_deriv)
    c = p_cheb_const
    C2L = [_cheb_to_gauss_1d(p, s_, c) for p, s_ in ((px, scl_x), (py, scl_y), (pz, scl_z))]
    if dir == 0:
        P_out = np.kron(C2L[1], C2L[2])
    elif dir == 1:
        P_out = np.kron(C2L[0], C2L[2])
    else:
        P_out = np.kron(C2L[0], C2L[1])
    precompute_local_S_ops.last_info = info
    return C_dir, P_out, XYu


# ---------------------------------------------------------------------------
# Fast local_S: fused L assembly + cached geometry/ops
# ---------------------------------------------------------------------------

# Coefficient key -> (kind, i, j). kind 0 = zero-order, 1 = first-order, 2 = second-order
_COEFF_DECODE = {
    'c': (0, None, None),
    'c1': (1, 0, None), 'c2': (1, 1, None), 'c3': (1, 2, None),
    'c11': (2, 0, 0), 'c12': (2, 0, 1), 'c13': (2, 0, 2),
    'c21': (2, 1, 0), 'c22': (2, 1, 1), 'c23': (2, 1, 2),
    'c31': (2, 2, 0), 'c32': (2, 2, 1), 'c33': (2, 2, 2),
}


def local_S_fast(dir, geom, diffops, ops_pkg, coeffs, origin, forcing):
    """
    Per-face local S and forcing trace b_dir, using precomputed per-direction
    geometry and operators.

    Parameters
    ----------
    dir : int
    geom : tuple from precompute_geometry(dir, ...)
    diffops : tuple (Dx_3d, Dy_3d, Dz_3d, Dij) from precompute_diffops(dir, ...)
    ops_pkg : tuple (C_dir, P_out, XYu) from precompute_local_S_ops(dir, ...)
    coeffs : dict, scalar or callable per entry
    origin : (x0, y0, z0)
    forcing : callable / scalar / None
    """
    (XY, Ii_dir, Ib_dir, Ibox, Ibox_inv,
     Ic_dir, Ic_edge,
     cl_xy_idx, cl_source_flag, cl_source_pos,
     *_) = geom
    Dx_3d, Dy_3d, Dz_3d, Dij, L_buf, tmp_buf = diffops
    C_dir, P_out, XYu = ops_pkg

    N = XY.shape[0]
    x0, y0, z0 = origin

    # Only allocate shifted-coordinate arrays if any user coefficient (or forcing)
    # actually needs them (i.e., is a callable). For all-scalar constant-coefficient
    # cases these are unused.
    need_coords = any(callable(v) for v in coeffs.values()) or callable(forcing)
    if need_coords:
        xg = XY[:, 0] + x0
        yg = XY[:, 1] + y0
        zg = XY[:, 2] + z0
    else:
        xg = yg = zg = None  # unused

    # Fused L assembly: one pass over user-supplied coeffs only.
    # Reuse the preallocated L_buf (zero-fill in place).
    L = L_buf
    L.fill(0.0)
    D1 = [Dx_3d, Dy_3d, Dz_3d]
    diag_idx = np.arange(N)
    for key, v in coeffs.items():
        if key not in _COEFF_DECODE:
            raise KeyError(f"Unknown coefficient key {key!r}")
        # Sample coefficient on the merged box.
        if callable(v):
            c = np.asarray(v(xg, yg, zg), dtype=float)
        elif v == 0.0:
            continue
        else:
            c = v   # scalar

        kind, i, j = _COEFF_DECODE[key]
        if kind == 0:
            L[diag_idx, diag_idx] += c
        elif kind == 1:
            D_term = D1[i]
            if np.isscalar(c):
                # L += c * D_term (in place, using tmp_buf to avoid a temporary)
                np.multiply(D_term, c, out=tmp_buf)
                L += tmp_buf
            else:
                np.multiply(c[:, None], D_term, out=tmp_buf)
                L += tmp_buf
        else:
            D_term = Dij[i][j]
            if np.isscalar(c):
                np.multiply(D_term, c, out=tmp_buf)
                L += tmp_buf
            else:
                np.multiply(c[:, None], D_term, out=tmp_buf)
                L += tmp_buf

    # Static-condensation pipeline using cached ops
    Lii = L[np.ix_(Ii_dir, Ii_dir)]
    Lii_lu = sla.lu_factor(Lii)
    Lib_box = L[np.ix_(Ii_dir, Ib_dir)][:, Ibox]

    u_int = -sla.lu_solve(Lii_lu, Lib_box @ C_dir)
    centerline_int = u_int[Ic_dir, :]
    centerline_edge = C_dir[Ibox_inv[Ic_edge], :]

    n_center = len(cl_xy_idx)
    centerline_trace = np.empty((n_center, C_dir.shape[1]))
    int_mask = (cl_source_flag == 0)
    centerline_trace[int_mask, :] = centerline_int[cl_source_pos[int_mask], :]
    centerline_trace[~int_mask, :] = centerline_edge[cl_source_pos[~int_mask], :]

    S_dir = P_out @ centerline_trace

    # Forcing
    if forcing is None:
        b_dir = np.zeros(S_dir.shape[0])
    else:
        if callable(forcing):
            # need_coords above already ensured xg/yg/zg exist in this branch
            fi = np.asarray(forcing(xg[Ii_dir], yg[Ii_dir], zg[Ii_dir]), dtype=float)
            if fi.ndim == 0:
                fi = np.full(len(Ii_dir), float(fi))
        else:
            if forcing == 0.0:
                b_dir = np.zeros(S_dir.shape[0])
                return S_dir, b_dir, Lii_lu
            fi = np.full(len(Ii_dir), float(forcing))
        if np.all(fi == 0.0):
            b_dir = np.zeros(S_dir.shape[0])
        else:
            u_part = sla.lu_solve(Lii_lu, fi)
            cl_vec = np.zeros(n_center)
            cl_vec[int_mask] = u_part[Ic_dir[cl_source_pos[int_mask]]]
            b_dir = P_out @ cl_vec

    return S_dir, b_dir, Lii_lu


def compute_forcing_trace(dir, geom, ops_pkg, Lii_lu, origin, forcing):
    """
    Compute the per-face forcing trace b_dir for a constant-coefficient problem,
    reusing the cached LU factorisation of Lii (translation-invariant).

    Skips L assembly and the homogeneous solve entirely.
    """
    (XY, Ii_dir, Ib_dir, Ibox, Ibox_inv,
     Ic_dir, Ic_edge,
     cl_xy_idx, cl_source_flag, cl_source_pos,
     *_) = geom
    _, P_out, _ = ops_pkg

    x0, y0, z0 = origin
    n_out = P_out.shape[0]
    n_center = len(cl_xy_idx)
    int_mask = (cl_source_flag == 0)

    if callable(forcing):
        xg = XY[Ii_dir, 0] + x0
        yg = XY[Ii_dir, 1] + y0
        zg = XY[Ii_dir, 2] + z0
        fi = np.asarray(forcing(xg, yg, zg), dtype=float)
        if fi.ndim == 0:
            fi = np.full(len(Ii_dir), float(fi))
    else:
        if forcing == 0.0:
            return np.zeros(n_out)
        fi = np.full(len(Ii_dir), float(forcing))

    if np.all(fi == 0.0):
        return np.zeros(n_out)

    u_part = sla.lu_solve(Lii_lu, fi)
    cl_vec = np.zeros(n_center)
    cl_vec[int_mask] = u_part[Ic_dir[cl_source_pos[int_mask]]]
    return P_out @ cl_vec



def XYU(dir, px, py, pz, scl_x, scl_y, scl_z):
    """
    Legendre DOF coordinates on the 6 surrounding faces of the merged box-pair.

    Each face has its own p x p (or 2p x p) Legendre tensor grid. The row
    ordering for doubled faces is (sub-box-outer, in-face-a, in-face-b-inner)
    to match the contiguous-by-sub-box memory layout that construct_SOMS_sparse
    expects.

    Face block order: [Left, Front, Down, Up, Back, Right].
    """
    xleg = _legendre_1d(px, scl_x)[0]
    yleg = _legendre_1d(py, scl_y)[0]
    zleg = _legendre_1d(pz, scl_z)[0]

    ones_x = np.ones(px); ones_y = np.ones(py); ones_z = np.ones(pz)

    def _face(a_pts, b_pts, fixed_axis, fixed_val, a_axis, b_axis,
              double_axis_flag, scl_d, n_sb):
        """
        Build face DOFs with (a outer, b inner) layout per sub-box, and
        sub-box as the outermost index when n_sb > 1.
        double_axis_flag = 'a' or 'b' if doubled in that axis (n_sb=2).
        """
        pa, pb = len(a_pts), len(b_pts)
        rows = pa * pb
        out = np.zeros((n_sb * rows, 3))
        for sb in range(n_sb):
            sl = slice(sb * rows, (sb + 1) * rows)
            a_disp = (sb * scl_d) if double_axis_flag == 'a' else 0.0
            b_disp = (sb * scl_d) if double_axis_flag == 'b' else 0.0
            out[sl, a_axis] = np.kron(a_pts + a_disp, np.ones(pb))
            out[sl, b_axis] = np.kron(np.ones(pa), b_pts + b_disp)
            out[sl, fixed_axis] = fixed_val
        return out

    if dir == 0:
        # Joined in x. End faces L/R (yz, no double); side faces F/B (xz, double in x),
        # D/U (xy, double in x). For F/B and D/U, x is the a-axis (outer in template).
        XYul = _face(yleg, zleg, 0, 0.0, 1, 2, None, 0.0, 1)
        XYuf = _face(xleg, zleg, 1, 0.0, 0, 2, 'a', scl_x, 2)
        XYud = _face(xleg, yleg, 2, 0.0, 0, 1, 'a', scl_x, 2)
        XYur = XYul.copy(); XYur[:, 0] = 2 * scl_x
        XYub = XYuf.copy(); XYub[:, 1] = scl_y
        XYuu = XYud.copy(); XYuu[:, 2] = scl_z
    elif dir == 1:
        # Joined in y. End faces F/B (xz, no double); side faces L/R (yz, double in y),
        # D/U (xy, double in y). For L/R, y is a-axis. For D/U, y is b-axis (inner).
        XYul = _face(yleg, zleg, 0, 0.0, 1, 2, 'a', scl_y, 2)
        XYuf = _face(xleg, zleg, 1, 0.0, 0, 2, None, 0.0, 1)
        XYud = _face(xleg, yleg, 2, 0.0, 0, 1, 'b', scl_y, 2)
        XYur = XYul.copy(); XYur[:, 0] = scl_x
        XYub = XYuf.copy(); XYub[:, 1] = 2 * scl_y
        XYuu = XYud.copy(); XYuu[:, 2] = scl_z
    else:  # dir == 2
        # Joined in z. End faces D/U (xy, no double); side faces L/R (yz, double in z),
        # F/B (xz, double in z). For L/R: z is b-axis. For F/B: z is b-axis.
        XYul = _face(yleg, zleg, 0, 0.0, 1, 2, 'b', scl_z, 2)
        XYuf = _face(xleg, zleg, 1, 0.0, 0, 2, 'b', scl_z, 2)
        XYud = _face(xleg, yleg, 2, 0.0, 0, 1, None, 0.0, 1)
        XYur = XYul.copy(); XYur[:, 0] = scl_x
        XYub = XYuf.copy(); XYub[:, 1] = scl_y
        XYuu = XYud.copy(); XYuu[:, 2] = 2 * scl_z

    XYu = np.concatenate([XYul, XYuf, XYud, XYuu, XYub, XYur], axis=0)
    face_sizes = [XYul.shape[0], XYuf.shape[0], XYud.shape[0],
                  XYuu.shape[0], XYub.shape[0], XYur.shape[0]]
    cumlen = np.concatenate([[0], np.cumsum(face_sizes)])
    Iul, Iuf, Iud, Iuu, Iub, Iur = [np.arange(cumlen[i], cumlen[i + 1]) for i in range(6)]

    return XYu, Iul, Iuf, Iud, Iuu, Iub, Iur


# ---------------------------------------------------------------------------
# Helper: build the lift operator for a single face
# ---------------------------------------------------------------------------

def _face_lift(dir, face_name, ops, px, py, pz, pj_x, pj_y, pj_z):
    """
    Build the 2D interpolation matrix mapping Legendre face DOFs to
    Cheb-with-endpoints values on the FULL face of the merged box (including
    edges and corners).

    Returns a matrix of shape (n_cheb_face_full, n_leg_face).

    The Cheb face has size n_cheb_face_full = pa_cheb * pb_cheb, where
    pa_cheb / pb_cheb are the full Cheb counts on each axis of that face
    (which is pj for the joined axis of the merged box, p for the others).

    Row ordering of the Cheb face matches the row ordering in Ib_dir for that
    face (which is governed by how the merged-box XY was built: x outer, y mid,
    z inner — when restricted to a face plane this becomes the two non-fixed
    axes in their natural x->y->z order).
    """
    L2Cx, L2Cy, L2Cz = ops['L2C_x'], ops['L2C_y'], ops['L2C_z']
    LS2CJx, LS2CJy, LS2CJz = ops['LS2CJ_x'], ops['LS2CJ_y'], ops['LS2CJ_z']

    # Identify which axis is joined and what op to use along each direction.
    # For a face perpendicular to axis `f_axis`, the in-face axes are the
    # remaining two, in the order (smaller_axis_index, larger_axis_index).
    # We need: along each in-face axis, the appropriate 1D Leg->Cheb op:
    #   - If that axis is the joined axis of the merged box: LS2CJ (input is 2p stacked)
    #   - Otherwise: L2C (input is p)
    # The 2D operator is a kron, with row ordering matching the XY natural order
    # (x outer, then y, then z restricted to the face).
    f_axis = {'L': 0, 'R': 0, 'F': 1, 'B': 1, 'D': 2, 'U': 2}[face_name]
    in_face_axes = [a for a in (0, 1, 2) if a != f_axis]   # already in increasing order
    a1, a2 = in_face_axes                                   # a1 < a2

    def axis_op(a):
        is_joined = (a == dir)
        if a == 0: return LS2CJx if is_joined else L2Cx
        if a == 1: return LS2CJy if is_joined else L2Cy
        if a == 2: return LS2CJz if is_joined else L2Cz

    op_a1 = axis_op(a1)
    op_a2 = axis_op(a2)

    # Column ordering: the Legendre face row ordering produced by XYU has
    # axis-a outer, axis-b inner where (a, b) = (a1, a2) in our face template,
    # BUT for doubled faces the sub-box outer convention applies. We need the
    # lift operator's columns to match XYU's row order on the Leg side.
    #
    # If neither axis is joined: cols are (a1_leg, a2_leg) outer/inner.
    #   Op = kron(op_a1, op_a2).
    # If a1 is joined (so op_a1 is LS2CJ with cols (sb_outer, leg_inner)):
    #   XYU produces (sb_outer, a1_leg, a2_leg). Op cols are (sb, a1_leg, a2_leg).
    #   kron(LS2CJ, L2C) has cols (LS2CJ_col, L2C_col) = (sb, a1_leg, a2_leg).  ✓
    # If a2 is joined (op_a2 is LS2CJ):
    #   XYU produces (sb_outer, a1_leg, a2_leg) [because doubled axis is inner of template].
    #   kron(L2C, LS2CJ) cols are (a1_leg, sb, a2_leg)  -- sb middle, WRONG.
    #   Instead use the split-concat trick:
    #     concat([kron(L2C, LS2CJ[:, :p]), kron(L2C, LS2CJ[:, p:])], axis=1)
    #     -> cols (sb_outer, a1_leg, a2_leg)  ✓
    if a1 == dir:
        # a1 is joined
        return np.kron(op_a1, op_a2)
    elif a2 == dir:
        # a2 is joined: split LS2CJ by sub-box
        p_joined_leg = op_a2.shape[1] // 2
        return np.concatenate([
            np.kron(op_a1, op_a2[:, :p_joined_leg]),
            np.kron(op_a1, op_a2[:, p_joined_leg:]),
        ], axis=1)
    else:
        # Neither axis is joined (end face)
        return np.kron(op_a1, op_a2)


# ---------------------------------------------------------------------------
# Local S matrix
# ---------------------------------------------------------------------------

def _resolve_coeffs_on_merged_box(coeffs, dir, px, py, pz,
                                  scl_x, scl_y, scl_z, origin):
    """
    Given user-supplied coefficient dict (scalars or vectorized callables),
    sample any callable on the merged-box collocation grid (translated by
    origin), and return a dict where every entry is either a scalar (passed
    through) or a 1D numpy array of length N = njx*njy*njz.

    The merged-box grid used here MUST match the XY ordering inside L_op.
    """
    # Reproduce L_op's joined-direction logic to get the local grid in
    # local coords [0, xlim] x [0, ylim] x [0, zlim].
    _, xpts = _cheb_1d(px, scl_x)
    _, ypts = _cheb_1d(py, scl_y)
    _, zpts = _cheb_1d(pz, scl_z)
    _, xpts2, _ = _joined_cheb_1d(px, scl_x)
    _, ypts2, _ = _joined_cheb_1d(py, scl_y)
    _, zpts2, _ = _joined_cheb_1d(pz, scl_z)

    if dir == 0:
        xj, yj, zj = xpts2, ypts, zpts
    elif dir == 1:
        xj, yj, zj = xpts, ypts2, zpts
    else:
        xj, yj, zj = xpts, ypts, zpts2

    njx, njy, njz = len(xj), len(yj), len(zj)
    ones_x, ones_y, ones_z = np.ones(njx), np.ones(njy), np.ones(njz)
    x_local = np.kron(np.kron(xj, ones_y), ones_z)
    y_local = np.kron(np.kron(ones_x, yj), ones_z)
    z_local = np.kron(np.kron(ones_x, ones_y), zj)

    # Shift into global coordinates if an origin is given. For coefficient
    # evaluation we need the global (x, y, z) physical positions.
    x0, y0, z0 = origin if origin is not None else (0.0, 0.0, 0.0)
    xg = x_local + x0
    yg = y_local + y0
    zg = z_local + z0

    keys = ['c11', 'c12', 'c13', 'c21', 'c22', 'c23', 'c31', 'c32', 'c33',
            'c1', 'c2', 'c3', 'c']
    resolved = {}
    for k in keys:
        if k not in coeffs:
            continue
        v = coeffs[k]
        if callable(v):
            arr = np.asarray(v(xg, yg, zg), dtype=float)
            if arr.ndim == 0:
                arr = np.full(len(xg), float(arr))
            resolved[k] = arr
        else:
            resolved[k] = v   # scalar passes through
    return resolved


def local_S(dir, px, py, pz, scl_x, scl_y, scl_z, coeffs, origin=None,
            forcing=None, check_ordering=False, p_cheb_const=P_CHEB_CONST,
            p_factor=P_FACTOR, weighted=True, face_avg=False, edge_deriv=True):
    """
    S_dir (and the forcing trace b_dir) for one merged box-pair, through the
    same pipeline as SOMS_solver_sparse (precompute_* + local_S_fast):

        u_centerline + S_dir @ u_surrounding = b_dir    (sign as in assembly)

    Returns S_dir (n_leg_centerline, n_leg_surrounding), b_dir.
    """
    kw = dict(p_cheb_const=p_cheb_const, p_factor=p_factor)
    geom = precompute_geometry(dir, px, py, pz, scl_x, scl_y, scl_z, **kw)
    diffops = precompute_diffops(dir, px, py, pz, scl_x, scl_y, scl_z, coeffs=coeffs, **kw)
    ops = precompute_local_S_ops(dir, geom, px, py, pz, scl_x, scl_y, scl_z,
                                 weighted=weighted, face_avg=face_avg,
                                 edge_deriv=edge_deriv, **kw)
    S_dir, b_dir, _ = local_S_fast(dir, geom, diffops, ops, coeffs,
                                   origin if origin is not None else (0., 0., 0.), forcing)
    if check_ordering:
        _check_local_ordering(dir, px, py, pz, scl_x, scl_y, scl_z,
                              S_dir, geom[0], geom[7], ops[2], p_cheb_const)
    return S_dir, b_dir


def _face_full_row_order(dir, face_name, XY, pj_x, pj_y, pj_z, px, py, pz):
    """
    Return the array of global XY indices for the full Cheb face of given name,
    in the row order produced by `_face_lift` (which is kron(a_op, b_op) along
    the two in-face axes a < b).

    The full-face row ordering of `_face_lift` is:
      - axis a1 (smaller index) outer
      - axis a2 (larger index) inner
      - if doubled in joined direction with sb-outer convention: sub-box outer
    """
    # Determine the fixed-axis coord value
    f_axis = {'L': 0, 'R': 0, 'F': 1, 'B': 1, 'D': 2, 'U': 2}[face_name]
    # Per face, the fixed value is 0 or the corresponding limit
    # We can look it up from XY by picking any node on the face plane.
    # Easier: identify by the partition convention.
    # The "L" face is x=0; "R" is x=xlim; etc.
    if face_name == 'L':   fixed_val = 0.0
    elif face_name == 'R': fixed_val = (2 * XY[:, 0].max() / 2) if dir != 0 else XY[:, 0].max()
    elif face_name == 'F': fixed_val = 0.0
    elif face_name == 'B': fixed_val = XY[:, 1].max()
    elif face_name == 'D': fixed_val = 0.0
    elif face_name == 'U': fixed_val = XY[:, 2].max()

    # Actually simpler: use the max along that axis or 0
    if face_name in ('L', 'F', 'D'):
        fixed_val = 0.0
    else:
        fixed_val = XY[:, f_axis].max()

    on_face = np.abs(XY[:, f_axis] - fixed_val) < 1e-10
    face_idx = np.where(on_face)[0]
    # XY natural order is x outer, y middle, z inner. Restricting to face_idx
    # preserves this order. So if f_axis == 0 (L or R), remaining order is
    # (y outer, z inner) — already what _face_lift produces (since a1=1, a2=2,
    # and kron(op_y, op_z) has y outer, z inner).
    # If f_axis == 1 (F or B), remaining order in face_idx is (x outer, z inner)
    # — matches kron(op_x, op_z).
    # If f_axis == 2 (D or U), remaining order is (x outer, y inner) — matches
    # kron(op_x, op_y).
    #
    # However, for doubled faces (when the joined direction is one of the in-face
    # axes), _face_lift uses split-concat which puts sb-outer when the joined
    # axis is a2. For sb-outer, the row order is (sb_outer, a1, a2_within_sb).
    # The natural XY order has joined-axis values interleaved (e.g. for dir=2
    # and face_name='L', joined axis is z=a2, full-face is (y outer, z inner)
    # with z covering both sub-boxes interleaved by Cheb-joined-full ordering.
    # Actually for joined-Cheb-full ordering on [0, 2*scl], the nodes are NOT
    # sb-outer — they're a single Cheb grid covering both sub-boxes. So
    # `_face_lift`'s output rows (which produce p_joined values along the
    # joined axis) are NOT sub-box-stacked but rather a single Cheb-joined
    # ordering. So actually there's NO sb-outer convention on the OUTPUT of
    # the lift — only on the INPUT side (which doesn't affect row ordering).
    # So the row ordering is straightforwardly natural XY order on the face.
    return face_idx


def _build_centerline_map(dir, XY, info, Ic_dir, Ic_edge):
    """
    Build a unified ordering of centerline-face nodes (p x p Cheb-full tensor
    on the two in-face axes of the centerline face). For each centerline node,
    record whether it's an interior (Ii_dir) or edge (Ib_dir) node and its
    index within that set.
    """
    xc = info['xc']
    Ii_dir = info['Ii_dir']
    Ib_dir = info['Ib_dir']

    on_center = np.abs(XY[:, dir] - xc) < 1e-10
    cl_xy_idx = np.where(on_center)[0]   # global indices in XY natural order
    # XY natural order: x outer, y mid, z inner. Restricted to a plane, this
    # gives natural order of the two in-face axes (smaller-axis outer).

    # For each centerline node, find whether it's in Ii_dir or Ib_dir, and its position.
    Ii_set = {int(v): i for i, v in enumerate(Ii_dir)}
    Ib_set = {int(v): i for i, v in enumerate(Ib_dir)}

    cl_source_flag = np.zeros(len(cl_xy_idx), dtype=np.int64)  # 0 = int, 1 = edge
    cl_source_pos = np.zeros(len(cl_xy_idx), dtype=np.int64)
    for i, g in enumerate(cl_xy_idx):
        if int(g) in Ii_set:
            cl_source_flag[i] = 0
            ii_pos = Ii_set[int(g)]
            ic_pos = np.where(Ic_dir == ii_pos)[0]
            assert len(ic_pos) == 1, \
                f"centerline node {g} (Ii_dir pos {ii_pos}) not found in Ic_dir"
            cl_source_pos[i] = ic_pos[0]
        else:
            cl_source_flag[i] = 1
            ib_pos = Ib_set[int(g)]
            ic_pos = np.where(Ic_edge == ib_pos)[0]
            assert len(ic_pos) == 1, \
                f"centerline node {g} (Ib_dir pos {ib_pos}) not found in Ic_edge"
            cl_source_pos[i] = ic_pos[0]

    return cl_xy_idx, cl_source_flag, cl_source_pos


def _check_local_ordering(dir, px, py, pz, scl_x, scl_y, scl_z,
                          S_dir, XY, cl_xy_idx, XYu, p_cheb_const=P_CHEB_CONST):
    """Sanity checks on shapes and centerline ordering."""
    # Centerline face has p_a * p_b Legendre nodes
    if dir == 0:
        expected_rows = py * pz
    elif dir == 1:
        expected_rows = px * pz
    else:
        expected_rows = px * py
    assert S_dir.shape[0] == expected_rows, \
        f"local_S({dir}): row count {S_dir.shape[0]} != {expected_rows}"

    assert S_dir.shape[1] == XYu.shape[0], \
        f"local_S({dir}): col count {S_dir.shape[1]} != {XYu.shape[0]}"

    # Centerline Cheb-full count
    c = p_cheb_const
    expected_cl = (px + c) * (py + c) if dir == 2 else \
        ((py + c) * (pz + c) if dir == 0 else (px + c) * (pz + c))
    assert len(cl_xy_idx) == expected_cl, \
        f"local_S({dir}): centerline full count {len(cl_xy_idx)} != {expected_cl}"


# ---------------------------------------------------------------------------
# Global DOFs (Legendre on every face)
# ---------------------------------------------------------------------------

def global_dofs(tiling, px, py, pz, Lx, Ly, Lz):
    Lx0, Ly0, Lz0 = tiling
    scl_x, scl_y, scl_z = Lx / Lx0, Ly / Ly0, Lz / Lz0


    xleg = _legendre_1d(px, scl_x)[0]
    yleg = _legendre_1d(py, scl_y)[0]
    zleg = _legendre_1d(pz, scl_z)[0]
    ones_x = np.ones(px); ones_y = np.ones(py); ones_z = np.ones(pz)

    xy = np.zeros((px * py, 3))
    xy[:, 0] = np.kron(xleg, ones_y); xy[:, 1] = np.kron(ones_x, yleg)

    yz = np.zeros((py * pz, 3))
    yz[:, 1] = np.kron(yleg, ones_z); yz[:, 2] = np.kron(ones_y, zleg)

    xz = np.zeros((px * pz, 3))
    xz[:, 0] = np.kron(xleg, ones_z); xz[:, 2] = np.kron(ones_x, zleg)

    nxy, nyz, nxz = xy.shape[0], yz.shape[0], xz.shape[0]

    # Closed-form counts
    n_yz_faces = (tiling[0] + 1) * tiling[1] * tiling[2]
    n_xz_faces = tiling[0] * (tiling[1] + 1) * tiling[2]
    n_xy_faces = tiling[0] * tiling[1] * (tiling[2] + 1)
    n_faces = n_yz_faces + n_xz_faces + n_xy_faces
    n_dofs = n_yz_faces * nyz + n_xz_faces * nxz + n_xy_faces * nxy

    # Preallocate
    XYtot = np.empty((n_dofs, 3))
    md_vec = np.empty(n_faces, dtype=np.int8)
    b_vec = np.empty(n_faces, dtype=bool)
    indx_vec = np.empty(n_faces, dtype=np.int64)
    indy_vec = np.empty(n_faces, dtype=np.int64)
    indz_vec = np.empty(n_faces, dtype=np.int64)

    dof_off = 0   # running DOF offset
    face_off = 0  # running face index

    for indx in range(tiling[0] + 1):
        x_off = indx * scl_x
        for indy in range(tiling[1]):
            y_off = indy * scl_y
            for indz in range(tiling[2]):
                z_off = indz * scl_z
                XYtot[dof_off:dof_off + nyz, 0] = yz[:, 0] + x_off
                XYtot[dof_off:dof_off + nyz, 1] = yz[:, 1] + y_off
                XYtot[dof_off:dof_off + nyz, 2] = yz[:, 2] + z_off
                dof_off += nyz
                md_vec[face_off] = 0
                b_vec[face_off] = (indx == 0 or indx == tiling[0])
                indx_vec[face_off] = indx
                indy_vec[face_off] = indy
                indz_vec[face_off] = indz
                face_off += 1

        if indx < tiling[0]:
            for indy in range(tiling[1] + 1):
                y_off = indy * scl_y
                for indz in range(tiling[2]):
                    z_off = indz * scl_z
                    XYtot[dof_off:dof_off + nxz, 0] = xz[:, 0] + x_off
                    XYtot[dof_off:dof_off + nxz, 1] = xz[:, 1] + y_off
                    XYtot[dof_off:dof_off + nxz, 2] = xz[:, 2] + z_off
                    dof_off += nxz
                    md_vec[face_off] = 1
                    b_vec[face_off] = (indy == 0 or indy == tiling[1])
                    indx_vec[face_off] = indx
                    indy_vec[face_off] = indy
                    indz_vec[face_off] = indz
                    face_off += 1

                if indy < tiling[1]:
                    for indz in range(tiling[2] + 1):
                        z_off = indz * scl_z
                        XYtot[dof_off:dof_off + nxy, 0] = xy[:, 0] + x_off
                        XYtot[dof_off:dof_off + nxy, 1] = xy[:, 1] + y_off
                        XYtot[dof_off:dof_off + nxy, 2] = xy[:, 2] + z_off
                        dof_off += nxy
                        md_vec[face_off] = 2
                        b_vec[face_off] = (indz == 0 or indz == tiling[2])
                        indx_vec[face_off] = indx
                        indy_vec[face_off] = indy
                        indz_vec[face_off] = indz
                        face_off += 1

    assert dof_off == n_dofs, f"DOF count mismatch: {dof_off} != {n_dofs}"
    assert face_off == n_faces, f"face count mismatch: {face_off} != {n_faces}"

    return XYtot, md_vec, b_vec, nxy, nyz, nxz, indx_vec, indy_vec, indz_vec


# ---------------------------------------------------------------------------
# Sparse assembly
# ---------------------------------------------------------------------------

def construct_SOMS_sparse(nxy, nyz, nxz, md_vec, b_vec, n_dofs, tiling,
                          indx_vec, indy_vec, indz_vec,
                          Sx, Sy, Sz,
                          ct_pde=True,
                          coeffs=None,
                          forcing=None,
                          bx=None, by=None, bz=None,
                          px=None, py=None, pz=None,
                          scl_x=None, scl_y=None, scl_z=None,
                          geom=None, diffops=None, ops_pkg=None,
                          Ii=None, Ib=None,
                          Lii_lu_x=None, Lii_lu_y=None, Lii_lu_z=None):
    """
    Build Sii and Sib directly in CSR format, and the global forcing vector
    ftild.  Avoids forming the full n_dofs x n_dofs Stot matrix.

    ``Ii`` and ``Ib`` are the interior / boundary DOF index arrays produced by
    ``global_dofs`` + the boundary-coordinate test in ``SOMS_solver_sparse``.
    They must be provided; ``SOMS_solver_sparse`` always supplies them.

    With forcing (any non-None argument), the system to solve is

        Sii @ u_i  =  -Sib @ u_b  +  ftild[Ii]

    If ct_pde is True and forcing is None, Sx/Sy/Sz are precomputed S-matrices
    used at every interior centerline face.  Otherwise local_S_fast is called
    per face using the precomputed per-direction contexts geom[dir], diffops[dir],
    ops_pkg[dir].
    """
    # ------------------------------------------------------------------
    # Partition information
    # ------------------------------------------------------------------
    # global_to_ii[g]  = local row in Sii  (or -1 if g is in Ib)
    # global_to_ib[g]  = local col in Sib  (or -1 if g is in Ii)
    # Every global DOF belongs to exactly one of Ii, Ib.
    n_ii = len(Ii)
    n_ib = len(Ib)

    global_to_ii = np.full(n_dofs, -1, dtype=np.int32)
    global_to_ib = np.full(n_dofs, -1, dtype=np.int32)
    global_to_ii[Ii] = np.arange(n_ii, dtype=np.int32)
    global_to_ib[Ib] = np.arange(n_ib, dtype=np.int32)

    # ------------------------------------------------------------------
    # Exact NNZ pre-pass for Sii and Sib
    # ------------------------------------------------------------------
    # Every source block is exactly one face's DOF range; b_vec[that face]
    # tells us whether all its DOFs are Ib (True) or Ii (False).
    # We run the same loop as assembly but only do b_vec lookups, giving
    # exact nnz counts before any allocation.
    nFYZ = tiling[1] * tiling[2] * nyz
    nFXZ = tiling[2] * nxz
    nFXY = (tiling[2] + 1) * nxy

    # Map DOF-offset -> face index (only face-boundary offsets are keys).
    _face_start = np.empty(len(md_vec), dtype=np.int64)
    _off = 0
    for _i in range(len(md_vec)):
        _face_start[_i] = _off
        _sz = nyz if md_vec[_i] == 0 else (nxz if md_vec[_i] == 1 else nxy)
        _off += _sz
    _start_to_face = {int(s): i for i, s in enumerate(_face_start)}

    sii_nnz_max = 0
    sib_nnz_max = 0
    _ctr = 0
    for _f in range(len(md_vec)):
        _md = md_vec[_f]
        _ix = indx_vec[_f]; _iy = indy_vec[_f]; _iz = indz_vec[_f]
        if _md == 2:
            _step_bk    = (tiling[2] + 1 - _iz) * nxy + (_iz - 1) * nxz
            _step_front = _iz * nxy + (tiling[2] + 1 - _iz) * nxz
            _step_right = ((tiling[1] - _iy) * tiling[2] * nxz
                           + (tiling[2] + 1) * (tiling[1] - _iy - 1) * nxy
                           + nxy * (tiling[2] + 1 - _iz)
                           + (_iz - 1) * nyz + _iy * tiling[2] * nyz)
            _start_left = (_ctr + _step_right
                           - tiling[2] * tiling[1] * nyz
                           - (tiling[2] + 1) * tiling[1] * nxy
                           - (tiling[1] + 1) * tiling[2] * nxz)
            _src_starts = [_start_left, _start_left + nyz,
                           _ctr - _step_front, _ctr - _step_front + nxz,
                           _ctr - nxy, _ctr + nxy,
                           _ctr + _step_bk, _ctr + _step_bk + nxz,
                           _ctr + _step_right, _ctr + _step_right + nyz]
            _src_sizes  = [nyz, nyz, nxz, nxz, nxy, nxy, nxz, nxz, nyz, nyz]
            _nT = nxy; _ctr += nxy
        elif _md == 1:
            _step_front  = nxz * tiling[2] + nxy * (tiling[2] + 1)
            _block_stride = nFYZ + (tiling[1] + 1) * nFXZ + tiling[1] * nFXY
            _sl1 = _ix * _block_stride + tiling[2] * nyz * (_iy - 1) + nyz * _iz
            _sl2 = _ix * _block_stride + tiling[2] * nyz * _iy       + nyz * _iz
            _sr1 = _sl1 + _block_stride; _sr2 = _sl2 + _block_stride
            _sd1 = _ix * _block_stride + nFYZ + _iy * nFXZ + (_iy - 1) * nFXY + _iz * nxy
            _sd2 = _sd1 + nFXY + nFXZ; _su1 = _sd1 + nxy; _su2 = _su1 + nFXY + nFXZ
            _src_starts = [_sl1, _sl2, _ctr - _step_front,
                           _sd1, _sd2, _su1, _su2,
                           _ctr + _step_front, _sr1, _sr2]
            _src_sizes  = [nyz, nyz, nxz, nxy, nxy, nxy, nxy, nxz, nyz, nyz]
            _nT = nxz; _ctr += nxz
        else:
            _step_right  = (nyz * tiling[2] * tiling[1]
                            + nxy * (tiling[2] + 1) * tiling[1]
                            + nxz * (tiling[1] + 1) * tiling[2])
            _block_stride = nFYZ + (tiling[1] + 1) * nFXZ + tiling[1] * nFXY
            _prev         = (_ix - 1) * _block_stride
            _sf1 = _prev + nFYZ + _iy * nFXZ + _iy * nFXY + _iz * nxz
            _sf2 = _sf1 + nFYZ + tiling[1] * nFXY + (tiling[1] + 1) * nFXZ
            _sb1 = _sf1 + nFXY + nFXZ; _sb2 = _sf2 + nFXY + nFXZ
            _sd1 = _prev + nFYZ + (_iy + 1) * nFXZ + _iy * nFXY + _iz * nxy
            _sd2 = _sd1 + tiling[1] * nFXY + (tiling[1] + 1) * nFXZ + nFYZ
            _su1 = _sd1 + nxy; _su2 = _sd2 + nxy
            _src_starts = [_ctr - _step_right,
                           _sf1, _sf2, _sd1, _sd2, _su1, _su2,
                           _sb1, _sb2, _ctr + _step_right]
            _src_sizes  = [nyz, nxz, nxz, nxy, nxy, nxy, nxy, nxz, nxz, nyz]
            _nT = nyz; _ctr += nyz
        if not b_vec[_f]:
            _n_ib = sum(_src_sizes[_k] for _k, _s in enumerate(_src_starts)
                        if b_vec[_start_to_face[_s]])
            _n_ii = sum(_src_sizes) - _n_ib
            sii_nnz_max += _nT * (_n_ii + 1)   # +1 for diagonal
            sib_nnz_max += _nT * _n_ib

    sii_data    = np.empty(sii_nnz_max, dtype=np.float64)
    sii_indices = np.empty(sii_nnz_max, dtype=np.int32)
    sii_indptr  = np.zeros(n_ii + 1, dtype=np.int64)   # nnz may exceed 2^31

    sib_data    = np.empty(sib_nnz_max, dtype=np.float64)
    sib_indices = np.empty(sib_nnz_max, dtype=np.int32)
    sib_indptr  = np.zeros(n_ii + 1, dtype=np.int64)   # nnz may exceed 2^31

    sii_nnz = 0
    sib_nnz = 0

    ftild = np.zeros(n_dofs)
    ctr = 0

    def _write_interior_face(target, source, S_local):
        """
        For each row in `target` (all in Ii), scatter the off-diagonal entries
        in `source` into Sii (sources in Ii) or Sib (sources in Ib), and write
        the +1 diagonal into Sii.  All per-row column lists are kept sorted.
        """
        nonlocal sii_nnz, sib_nnz
        nT = len(target)
        nS = len(source)

        # Classify source columns once per face.
        src_ii_local = global_to_ii[source]   # -1 where source is in Ib
        src_ib_local = global_to_ib[source]   # -1 where source is in Ii
        in_ii = src_ii_local >= 0             # boolean mask, length nS
        in_ib = ~in_ii

        # Sorted local column indices for each sub-matrix (needed for CSR).
        src_ii_cols = src_ii_local[in_ii]     # already in global order -> sort
        src_ib_cols = src_ib_local[in_ib]

        # Argsort within each sub-group (global source order is not necessarily
        # sorted in local Ii / Ib index space).
        perm_ii = np.argsort(src_ii_cols, kind='stable')
        perm_ib = np.argsort(src_ib_cols, kind='stable')
        src_ii_cols_sorted = src_ii_cols[perm_ii]
        src_ib_cols_sorted = src_ib_cols[perm_ib]

        # S_local columns that map to Ii / Ib (indices into the nS source axis).
        orig_ii = np.where(in_ii)[0][perm_ii]   # column positions in S_local -> Sii
        orig_ib = np.where(in_ib)[0][perm_ib]   # column positions in S_local -> Sib

        for k in range(nT):
            r_global = int(target[k])
            r_ii     = int(global_to_ii[r_global])   # local Sii row

            # --- Sii row: off-diagonal (Ii sources) + diagonal ---
            diag_col = r_ii
            n_ii_src = len(src_ii_cols_sorted)
            ins = int(np.searchsorted(src_ii_cols_sorted, diag_col))

            # left of diag
            sii_indices[sii_nnz : sii_nnz + ins] = src_ii_cols_sorted[:ins]
            sii_data   [sii_nnz : sii_nnz + ins] = -S_local[k, orig_ii[:ins]]
            sii_nnz += ins
            # diagonal
            sii_indices[sii_nnz] = diag_col
            sii_data   [sii_nnz] = 1.0
            sii_nnz += 1
            # right of diag
            sii_indices[sii_nnz : sii_nnz + n_ii_src - ins] = src_ii_cols_sorted[ins:]
            sii_data   [sii_nnz : sii_nnz + n_ii_src - ins] = -S_local[k, orig_ii[ins:]]
            sii_nnz += n_ii_src - ins

            sii_indptr[r_ii + 1] = sii_nnz

            # --- Sib row: Ib sources only (already sorted) ---
            n_ib_src = len(src_ib_cols_sorted)
            sib_indices[sib_nnz : sib_nnz + n_ib_src] = src_ib_cols_sorted
            sib_data   [sib_nnz : sib_nnz + n_ib_src] = -S_local[k, orig_ib]
            sib_nnz += n_ib_src
            sib_indptr[r_ii + 1] = sib_nnz

    def _write_boundary_face(target):
        """Boundary DOFs: identity rows in Sii (they are in Ii? No — boundary
        faces have all their DOFs in Ib, so they produce NO rows in Sii/Sib).
        We simply skip them; Sii/Sib only have rows for Ii DOFs."""
        pass  # boundary face DOFs are in Ib; they have no rows in Sii or Sib

    for indxyz in range(len(md_vec)):
        match md_vec[indxyz]:
            case 2:
                target = np.arange(ctr, ctr + nxy)
                step_up = nxy
                step_down = nxy
                step_bk = (tiling[2] + 1 - indz_vec[indxyz]) * nxy + (indz_vec[indxyz] - 1) * nxz
                step_front = indz_vec[indxyz] * nxy + (tiling[2] + 1 - indz_vec[indxyz]) * nxz
                step_right = (
                    (tiling[1] - indy_vec[indxyz]) * tiling[2] * nxz
                    + (tiling[2] + 1) * (tiling[1] - indy_vec[indxyz] - 1) * nxy
                    + nxy * (tiling[2] + 1 - indz_vec[indxyz])
                    + (indz_vec[indxyz] - 1) * nyz
                    + indy_vec[indxyz] * tiling[2] * nyz
                )
                start_left = (ctr + step_right
                              - tiling[2] * tiling[1] * nyz
                              - (tiling[2] + 1) * tiling[1] * nxy
                              - (tiling[1] + 1) * tiling[2] * nxz)
                source = np.concatenate([
                    np.arange(start_left,       start_left + 2 * nyz),
                    np.arange(ctr - step_front, ctr - step_front + 2 * nxz),
                    np.arange(ctr - step_down,  ctr - step_down + nxy),
                    np.arange(ctr + step_up,    ctr + step_up + nxy),
                    np.arange(ctr + step_bk,    ctr + step_bk + 2 * nxz),
                    np.arange(ctr + step_right, ctr + step_right + 2 * nyz),
                ])
                ctr += nxy
                if not b_vec[indxyz]:
                    origin = (indx_vec[indxyz] * scl_x,
                              indy_vec[indxyz] * scl_y,
                              (indz_vec[indxyz] - 1) * scl_z)
                    if ct_pde:
                        S_local = Sz
                        if forcing is not None:
                            b_local = compute_forcing_trace(
                                2, geom[2], ops_pkg[2], Lii_lu_z, origin, forcing)
                        else:
                            b_local = None
                    else:
                        S_local, b_local, _ = local_S_fast(
                            2, geom[2], diffops[2], ops_pkg[2],
                            coeffs, origin, forcing,
                        )
                    _write_interior_face(target, source, S_local)
                    if b_local is not None:
                        ftild[target] += b_local
                else:
                    _write_boundary_face(target)
            case 1:
                target = np.arange(ctr, ctr + nxz)
                step_front = nxz * tiling[2] + nxy * (tiling[2] + 1)
                step_back = step_front
                block_stride = nFYZ + (tiling[1] + 1) * nFXZ + tiling[1] * nFXY
                start_left1 = indx_vec[indxyz] * block_stride + tiling[2] * nyz * (indy_vec[indxyz] - 1) + nyz * indz_vec[indxyz]
                start_left2 = indx_vec[indxyz] * block_stride + tiling[2] * nyz * indy_vec[indxyz]      + nyz * indz_vec[indxyz]
                start_right1 = start_left1 + block_stride
                start_right2 = start_left2 + block_stride
                start_down1 = indx_vec[indxyz] * block_stride + nFYZ + indy_vec[indxyz] * nFXZ + (indy_vec[indxyz] - 1) * nFXY + indz_vec[indxyz] * nxy
                start_down2 = start_down1 + nFXY + nFXZ
                start_up1 = start_down1 + nxy
                start_up2 = start_up1   + nFXY + nFXZ
                source = np.concatenate([
                    np.arange(start_left1,      start_left1  + nyz),
                    np.arange(start_left2,      start_left2  + nyz),
                    np.arange(ctr - step_back,  ctr - step_back  + nxz),
                    np.arange(start_down1,      start_down1  + nxy),
                    np.arange(start_down2,      start_down2  + nxy),
                    np.arange(start_up1,        start_up1    + nxy),
                    np.arange(start_up2,        start_up2    + nxy),
                    np.arange(ctr + step_front, ctr + step_front + nxz),
                    np.arange(start_right1,     start_right1 + nyz),
                    np.arange(start_right2,     start_right2 + nyz),
                ])
                ctr += nxz
                if not b_vec[indxyz]:
                    origin = (indx_vec[indxyz] * scl_x,
                              (indy_vec[indxyz] - 1) * scl_y,
                              indz_vec[indxyz] * scl_z)
                    if ct_pde:
                        S_local = Sy
                        if forcing is not None:
                            b_local = compute_forcing_trace(
                                1, geom[1], ops_pkg[1], Lii_lu_y, origin, forcing)
                        else:
                            b_local = None
                    else:
                        S_local, b_local, _ = local_S_fast(
                            1, geom[1], diffops[1], ops_pkg[1],
                            coeffs, origin, forcing,
                        )
                    _write_interior_face(target, source, S_local)
                    if b_local is not None:
                        ftild[target] += b_local
                else:
                    _write_boundary_face(target)
            case 0:
                target = np.arange(ctr, ctr + nyz)
                step_right = (
                    nyz * tiling[2] * tiling[1]
                    + nxy * (tiling[2] + 1) * tiling[1]
                    + nxz * (tiling[1] + 1) * tiling[2]
                )
                step_left = step_right
                block_stride = nFYZ + (tiling[1] + 1) * nFXZ + tiling[1] * nFXY
                prev_block = (indx_vec[indxyz] - 1) * block_stride
                start_front1 = prev_block + nFYZ + indy_vec[indxyz] * nFXZ + indy_vec[indxyz] * nFXY + indz_vec[indxyz] * nxz
                start_front2 = start_front1 + nFYZ + tiling[1] * nFXY + (tiling[1] + 1) * nFXZ
                start_back1 = start_front1 + nFXY + nFXZ
                start_back2 = start_front2 + nFXY + nFXZ
                start_down1 = prev_block + nFYZ + (indy_vec[indxyz] + 1) * nFXZ + indy_vec[indxyz] * nFXY + indz_vec[indxyz] * nxy
                start_down2 = start_down1 + tiling[1] * nFXY + (tiling[1] + 1) * nFXZ + nFYZ
                start_up1 = start_down1 + nxy
                start_up2 = start_down2 + nxy
                source = np.concatenate([
                    np.arange(ctr - step_left,  ctr - step_left  + nyz),
                    np.arange(start_front1,     start_front1 + nxz),
                    np.arange(start_front2,     start_front2 + nxz),
                    np.arange(start_down1,      start_down1  + nxy),
                    np.arange(start_down2,      start_down2  + nxy),
                    np.arange(start_up1,        start_up1    + nxy),
                    np.arange(start_up2,        start_up2    + nxy),
                    np.arange(start_back1,      start_back1  + nxz),
                    np.arange(start_back2,      start_back2  + nxz),
                    np.arange(ctr + step_right, ctr + step_right + nyz),
                ])
                ctr += nyz
                if not b_vec[indxyz]:
                    origin = ((indx_vec[indxyz] - 1) * scl_x,
                              indy_vec[indxyz] * scl_y,
                              indz_vec[indxyz] * scl_z)
                    if ct_pde:
                        S_local = Sx
                        if forcing is not None:
                            b_local = compute_forcing_trace(
                                0, geom[0], ops_pkg[0], Lii_lu_x, origin, forcing)
                        else:
                            b_local = None
                    else:
                        S_local, b_local, _ = local_S_fast(
                            0, geom[0], diffops[0], ops_pkg[0],
                            coeffs, origin, forcing,
                        )
                    _write_interior_face(target, source, S_local)
                    if b_local is not None:
                        ftild[target] += b_local
                else:
                    _write_boundary_face(target)

    Sii = sp.csr_matrix(
        (sii_data, sii_indices, sii_indptr),
        shape=(n_ii, n_ii),
    )
    Sib = sp.csr_matrix(
        (sib_data, sib_indices, sib_indptr),
        shape=(n_ii, n_ib),
    )
    return Sii, Sib, ftild


def SOMS_solver_sparse(px, py, pz, nbx, nby, nbz, Lx=1., Ly=1., Lz=1.,
                       coeffs=None, ct_pde=True, forcing=None,
                       dbg=0, check_ordering=False,
                       p_cheb_const=P_CHEB_CONST, p_factor=P_FACTOR, weighted=True,
                       face_avg=False, edge_deriv=True):
    """
    Build the SOMS3D system Sii, Sib (and forcing trace ftild) for a general
    2nd-order elliptic PDE on the cuboid [0, Lx] x [0, Ly] x [0, Lz] tiled
    into nbx x nby x nbz blocks, with p x p Legendre face DOFs per face.

    The PDE is

        L u = sum_{ij} c_{ij}(x) d_i d_j u + sum_i c_i(x) d_i u + c(x) u = f(x)

    in non-divergence form, with possible right-hand side f.

    The solve is

        Sii @ u_i = -Sib @ u_b + ftild[Ii]

    where ftild[Ii] is the projection of the local particular solutions to
    each interior centerline face's Legendre nodes. Stot is unchanged by
    the presence of forcing.

    Parameters
    ----------
    coeffs : dict
        Subset of keys 'c11','c12','c13','c21','c22','c23','c31','c32','c33',
        'c1','c2','c3','c'. Each value is a Python scalar or a vectorized
        callable f(x, y, z).
    ct_pde : bool
        If True, coefficients assumed constant; Sx, Sy, Sz computed once
        for matrix assembly. If False, local S is computed per face.
    forcing : callable, scalar, or None
        Right-hand side f(x, y, z) of L u = f. None means f == 0 (the
        homogeneous case), in which case ftild is zero. If forcing is
        non-None, local_S is called per face even when ct_pde=True (since
        the forcing trace depends on the local origin).

    Returns
    -------
    p_cheb_const : domino grid has p + p_cheb_const Chebyshev nodes per
        direction across the merge (default 0, the original SOMS3D grid;
        2 matches an HPS leaf).
    p_factor : n_long = odd integer nearest p_factor * (p + p_cheb_const)
        nodes along the merge (default sqrt(2)).
    weighted : the lift E^+ (see boundary_lift) is the Gauss-weighted
        least-squares inverse of the domino boundary interpolation (default);
        False = unweighted.  For p_cheb_const > 0, E is rank deficient (the
        values along the domino's long edges are not seen by any Gauss node)
        and E^+ is the minimum-norm solution.
    face_avg : False (default) -> the joint lift E^+ above.  True -> HPS-style
        lift (face_avg_lift): each face lifted on its own (degree p - 1
        interpolation across the face, least squares along the merge), shared
        edge / corner nodes averaged over their faces.  Well defined for any
        p_cheb_const.
    edge_deriv : joint lift only.  True -> E^+ augmented with the edge
        derivative rows of boundary_lift (Chebyshev vs Gauss in-plane
        edge-normal derivatives), which removes the null space of E for
        p_cheb_const <= 2 (default True); ValueError for larger surpluses.

    Returns
    -------
    Sii, Sib : sparse CSR matrices
    ftild : ndarray of length n_dofs
        Global forcing trace. Use ftild[Ii] in the RHS of the interior solve.
    XYtot : (n_dofs, 3) array of global DOF coordinates
    Ii, Ib : index arrays for interior and boundary DOFs
    """
    if coeffs is None:
        coeffs = {'c11': 1., 'c22': 1., 'c33': 1.}

    tiling = [nbx, nby, nbz]
    scl_x, scl_y, scl_z = Lx / nbx, Ly / nby, Lz / nbz

    if dbg > 0: print("Precomputing per-direction geometry / diffops / lift-project ops ...")
    gkw = dict(p_cheb_const=p_cheb_const, p_factor=p_factor)
    geom = [precompute_geometry(d, px, py, pz, scl_x, scl_y, scl_z, **gkw) for d in (0, 1, 2)]
    diffops = [precompute_diffops(d, px, py, pz, scl_x, scl_y, scl_z, coeffs=coeffs, **gkw)
               for d in (0, 1, 2)]
    ops_pkg, lift_info = [], []
    for d in (0, 1, 2):
        ops_pkg.append(precompute_local_S_ops(d, geom[d], px, py, pz, scl_x, scl_y, scl_z,
                                              weighted=weighted, face_avg=face_avg,
                                              edge_deriv=edge_deriv, **gkw))
        lift_info.append(precompute_local_S_ops.last_info)
    SOMS_solver_sparse.lift_info = lift_info
    if dbg > 0:
        for d, li in enumerate(lift_info):
            print(f"  dir {d}: grid {grid_counts([px, py, pz][d], p_cheb_const, p_factor)}, "
                  f"E {li['shape_E']}, rank {li['rank']}, nullity {li['nullity']}, "
                  f"cond {li['cond']:.2e}")

    if ct_pde:
        if dbg > 0: print("Computing local S matrices (constant-coefficient mode) ...")
        Sx, _, Lii_lu_x = local_S_fast(0, geom[0], diffops[0], ops_pkg[0],
                                        coeffs, (0., 0., 0.), None)
        Sy, _, Lii_lu_y = local_S_fast(1, geom[1], diffops[1], ops_pkg[1],
                                        coeffs, (0., 0., 0.), None)
        Sz, _, Lii_lu_z = local_S_fast(2, geom[2], diffops[2], ops_pkg[2],
                                        coeffs, (0., 0., 0.), None)
        if dbg > 0: print(f"  Sx: {Sx.shape}")
        # diffops is no longer needed: S_local = Sx/Sy/Sz for all faces,
        # and b_local uses the cached Lii_lu factors.
        diffops = None
    else:
        if dbg > 0: print("Variable-coefficient mode: local S computed per face.")
        Sx = Sy = Sz = None
        Lii_lu_x = Lii_lu_y = Lii_lu_z = None

    XYtot, md_vec, b_vec, nxy, nyz, nxz, indx_vec, indy_vec, indz_vec = \
        global_dofs(tiling, px, py, pz, Lx, Ly, Lz)
    n_dofs = XYtot.shape[0]

    if check_ordering:
        unique = np.unique(np.round(XYtot, 12), axis=0)
        assert unique.shape[0] == XYtot.shape[0], "DOF uniqueness violated"

    # Compute Ii / Ib before assembly so construct_SOMS_sparse can build
    # Sii and Sib directly without forming the full n_dofs x n_dofs Stot.
    x, y, z = XYtot[:, 0], XYtot[:, 1], XYtot[:, 2]
    Ib = np.where(
        (np.abs(x) < 1e-10) | (np.abs(x - Lx) < 1e-10) |
        (np.abs(y) < 1e-10) | (np.abs(y - Ly) < 1e-10) |
        (np.abs(z) < 1e-10) | (np.abs(z - Lz) < 1e-10)
    )[0]
    Ii = np.setdiff1d(np.arange(n_dofs), Ib)

    if dbg > 0: print(f"  n_dofs = {n_dofs}, n_ii = {len(Ii)}, n_ib = {len(Ib)}")
    Sii, Sib, ftild = construct_SOMS_sparse(
        nxy, nyz, nxz, md_vec, b_vec, n_dofs,
        tiling, indx_vec, indy_vec, indz_vec, Sx, Sy, Sz,
        ct_pde=ct_pde, coeffs=coeffs, forcing=forcing,
        px=px, py=py, pz=pz,
        scl_x=scl_x, scl_y=scl_y, scl_z=scl_z,
        geom=geom, diffops=diffops, ops_pkg=ops_pkg,
        Ii=Ii, Ib=Ib,
        Lii_lu_x=Lii_lu_x, Lii_lu_y=Lii_lu_y, Lii_lu_z=Lii_lu_z,
    )
    return Sii, Sib, ftild, XYtot, Ii, Ib


def setup_mumps(Sii):
    import mumps
    ctx = mumps.Context()
    ctx.analyze(Sii)             # symbolic factorization (uses sparsity pattern only)
    ctx.factor(Sii)              # numeric factorization
    return ctx
def setup_mumps_transpose(Sii):
    import mumps
    ctx = mumps.Context()
    ctx.analyze(Sii.T)
    ctx.factor(Sii.T)
    return ctx

# ===========================================================================
#  NEUMANN BOUNDARY CLOSURE  (folded-in Poincare-Steklov / HPS leaf DtN)
# ---------------------------------------------------------------------------
#  Solve   L u = f  in Omega,   d u / dn = g_N  on dOmega,
#  with  L = c11 u_xx + c22 u_yy + c33 u_zz  (constant coeffs here).
#
#  Sii, Sib (interior value-consistency) and the forcing trace ftild are taken
#  unchanged from SOMS_solver_sparse.  Only the boundary rows Sbb, Sbi are built
#  here, from a local DtN computed on each boundary cube following the HPS leaf
#  recipe:  6 (or 10) p-Legendre faces -> p'-Chebyshev faces -> volume Chebyshev
#  solve -> normal derivative -> p-Legendre.  The Chebyshev (leaf) order exceeds
#  the Legendre (interface) order so the lift is injective and the local DtN
#  kernel is just the constant.
#
#  Pure Neumann => the global operator is singular with a 1-D null space (the
#  constant).  The discrete solvability condition is
#        oint_{dOmega} g_N dS  =  int_Omega f dV          (since L = +Delta),
#  i.e. WITHOUT forcing it reduces to  oint g_N = 0, and WITH forcing it becomes
#  oint g_N = int f.  This is handled automatically: the boundary RHS carries the
#  particular-solution flux  (g_N - d u_p/dn)  and the interior RHS carries ftild,
#  so the least-squares (min-norm) solve projects onto the compatible subspace
#  with the correct, forcing-dependent normalization, and returns the mean-zero
#  representative of the solution.
# ===========================================================================

def _nm_interp(src, tgt, nb):
    """Polynomial interpolation matrix (Chebyshev basis) from values at `src`
    nodes to values at `tgt` nodes; exact for degree nb-1."""
    a, b = src.min(), src.max()
    f = lambda v: 2.0 * (v - a) / (b - a) - 1.0
    Vs = chebpoly.chebvander(f(src), nb - 1)
    Vt = chebpoly.chebvander(f(tgt), nb - 1)
    return Vt @ np.linalg.inv(Vs)


def _nm_forcing_vals(forcing, X):
    if forcing is None:
        return None
    if callable(forcing):
        v = np.asarray(forcing(X[:, 0], X[:, 1], X[:, 2]), dtype=float)
        if v.ndim == 0:
            v = np.full(X.shape[0], float(v))
        return v
    if float(forcing) == 0.0:
        return None
    return np.full(X.shape[0], float(forcing))


_NM_FACES = ['xL', 'xR', 'yF', 'yB', 'zD', 'zU']
_NM_FNORM = {'xL': 0, 'xR': 0, 'yF': 1, 'yB': 1, 'zD': 2, 'zU': 2}
_NM_FEND = {'xL': 0, 'xR': 1, 'yF': 0, 'yB': 1, 'zD': 0, 'zU': 1}


def _nm_box_dtn(p, pv, sx, sy, sz, coeffs):
    """Non-overlapping single-cube DtN.  Leaf Chebyshev order pv > interface
    Legendre order p.  Returns SF[fk] (p^2 x 6 p^2) outward-normal-derivative
    operators, Legendre face coordinate layout, the forcing->boundary-flux
    operators Mforce[fk] (p^2 x n_int), Lii_lu, and interior node coords Xi."""
    s = [sx, sy, sz]
    D1 = [None] * 3; xc = [None] * 3; lp = [None] * 3
    for a in range(3):
        D1[a], xc[a] = _cheb_1d(pv, s[a]); lp[a] = _legendre_1d(p, s[a])[0]
    I = [np.eye(pv)] * 3; D2 = [D1[a] @ D1[a] for a in range(3)]; c = coeffs
    L = (c['c11'] * np.kron(np.kron(D2[0], I[1]), I[2])
         + c['c22'] * np.kron(np.kron(I[0], D2[1]), I[2])
         + c['c33'] * np.kron(np.kron(I[0], I[1]), D2[2]))
    XX, YY, ZZ = np.meshgrid(xc[0], xc[1], xc[2], indexing='ij')
    X = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], 1); N = pv ** 3
    lo = [xc[a][0] for a in range(3)]; hi = [xc[a][-1] for a in range(3)]
    bmask = np.zeros(N, bool)
    for a in range(3):
        bmask |= (np.abs(X[:, a] - lo[a]) < 1e-12) | (np.abs(X[:, a] - hi[a]) < 1e-12)
    Ib = np.where(bmask)[0]; Ii = np.where(~bmask)[0]
    L2C = [_nm_interp(lp[a], xc[a], p) for a in range(3)]
    C2L = [_nm_interp(xc[a], lp[a], pv) for a in range(3)]

    def fn(fk):
        nax = _NM_FNORM[fk]; lim = lo[nax] if _NM_FEND[fk] == 0 else hi[nax]
        idx = np.where(np.abs(X[:, nax] - lim) < 1e-12)[0]
        t = [a for a in (0, 1, 2) if a != nax]
        return idx[np.lexsort((X[idx, t[1]], X[idx, t[0]]))], t

    Lift = np.zeros((N, 6 * p * p)); cnt = np.zeros(N); legc = {}
    for fi, fk in enumerate(_NM_FACES):
        idx, t = fn(fk); blk = np.kron(L2C[t[0]], L2C[t[1]])
        cols = np.arange(fi * p * p, (fi + 1) * p * p)
        for r, nn in enumerate(idx):
            Lift[nn, cols] += blk[r]; cnt[nn] += 1
        nax = _NM_FNORM[fk]; lim = 0.0 if _NM_FEND[fk] == 0 else s[nax]
        T0, T1 = np.meshgrid(lp[t[0]], lp[t[1]], indexing='ij')
        fc = np.zeros((p * p, 3)); fc[:, t[0]] = T0.ravel(); fc[:, t[1]] = T1.ravel(); fc[:, nax] = lim
        legc[fk] = fc
    bm = cnt > 0; Lift[bm] /= cnt[bm, None]; LiftB = Lift[Ib]
    Lii_lu = sla.lu_factor(L[np.ix_(Ii, Ii)])
    G = -sla.lu_solve(Lii_lu, L[np.ix_(Ii, Ib)] @ LiftB)
    Dn3 = [np.kron(np.kron(D1[0], I[1]), I[2]), np.kron(np.kron(I[0], D1[1]), I[2]),
           np.kron(np.kron(I[0], I[1]), D1[2])]
    SF = {}; Mforce = {}
    for fk in _NM_FACES:
        nax = _NM_FNORM[fk]; sgn = -1.0 if _NM_FEND[fk] == 0 else 1.0
        idx, t = fn(fk); Dn = Dn3[nax]; proj = np.kron(C2L[t[0]], C2L[t[1]])
        SF[fk] = sgn * (proj @ (Dn[np.ix_(idx, Ii)] @ G + Dn[np.ix_(idx, Ib)] @ LiftB))
        Mforce[fk] = sgn * (proj @ Dn[np.ix_(idx, Ii)])    # @ (Lii^{-1} f_i)
    return dict(SF=SF, legcoords=legc, Mforce=Mforce, Lii_lu=Lii_lu, Xi=X[Ii])


def _nm_domino_dtn(d, p, pl, pt, s, coeffs):
    """Overlapping 2x1 domino DtN (merged along axis d).  Long axis pl Cheb over
    [0,2s]; square axes pt Cheb over [0,s].  Returns SF_lo/SF_hi (p^2 x 10 p^2),
    Legendre layout, forcing ops Mforce_lo/Mforce_hi, Lii_lu, Xi."""
    t = [a for a in (0, 1, 2) if a != d]; t0, t1 = t
    Ln = [0., 0., 0.]; Ln[d] = 2 * s; Ln[t0] = s; Ln[t1] = s
    order = [0, 0, 0]; order[d] = pl; order[t0] = pt; order[t1] = pt
    xc = [None] * 3; D1 = [None] * 3
    for a in range(3):
        D1[a], xc[a] = _cheb_1d(order[a], Ln[a])
    I = [np.eye(order[a]) for a in range(3)]; D2 = [D1[a] @ D1[a] for a in range(3)]; c = coeffs
    L = (c['c11'] * np.kron(np.kron(D2[0], I[1]), I[2])
         + c['c22'] * np.kron(np.kron(I[0], D2[1]), I[2])
         + c['c33'] * np.kron(np.kron(I[0], I[1]), D2[2]))
    XX, YY, ZZ = np.meshgrid(xc[0], xc[1], xc[2], indexing='ij')
    X = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], 1)
    N = order[0] * order[1] * order[2]
    lo = [xc[a][0] for a in range(3)]; hi = [xc[a][-1] for a in range(3)]
    bmask = np.zeros(N, bool)
    for a in range(3):
        bmask |= (np.abs(X[:, a] - lo[a]) < 1e-12) | (np.abs(X[:, a] - hi[a]) < 1e-12)
    Ib = np.where(bmask)[0]; Ii = np.where(~bmask)[0]
    legf = lambda c0: _legendre_1d(p, s)[0] + c0
    L2Cp = lambda ax: _nm_interp(legf(0.0), xc[ax], p)
    LS2C = _nm_interp(np.concatenate([legf(0.0), legf(s)]), xc[d], 2 * p)
    fci = lambda pax, lim, O, Inr: (lambda idx: idx[np.lexsort((X[idx, Inr], X[idx, O]))])(
        np.where(np.abs(X[:, pax] - lim) < 1e-12)[0])
    Lift = np.zeros((N, 10 * p * p)); cnt = np.zeros(N); legc = []; col = 0
    for lim in (lo[d], hi[d]):
        idx = fci(d, lim, t0, t1); blk = np.kron(L2Cp(t0), L2Cp(t1)); cols = np.arange(col, col + p * p)
        for r, nn in enumerate(idx):
            Lift[nn, cols] += blk[r]; cnt[nn] += 1
        T0, T1 = np.meshgrid(legf(0.0), legf(0.0), indexing='ij')
        fc = np.zeros((p * p, 3)); fc[:, t0] = T0.ravel(); fc[:, t1] = T1.ravel()
        fc[:, d] = 0.0 if lim == lo[d] else 2 * s
        legc.append(fc); col += p * p
    for pax in (t0, t1):
        oth = t1 if pax == t0 else t0
        for lim in (lo[pax], hi[pax]):
            idx = fci(pax, lim, d, oth); blk = np.kron(LS2C, L2Cp(oth)); cols = np.arange(col, col + 2 * p * p)
            for r, nn in enumerate(idx):
                Lift[nn, cols] += blk[r]; cnt[nn] += 1
            for sub in (0, 1):
                D0, OO = np.meshgrid(legf(sub * s), legf(0.0), indexing='ij')
                fc = np.zeros((p * p, 3)); fc[:, d] = D0.ravel(); fc[:, oth] = OO.ravel()
                fc[:, pax] = 0.0 if lim == lo[pax] else s
                legc.append(fc)
            col += 2 * p * p
    bm = cnt > 0; Lift[bm] /= cnt[bm, None]; LiftB = Lift[Ib]
    Lii_lu = sla.lu_factor(L[np.ix_(Ii, Ii)])
    G = -sla.lu_solve(Lii_lu, L[np.ix_(Ii, Ib)] @ LiftB)
    Dn = [np.kron(np.kron(D1[0], I[1]), I[2]), np.kron(np.kron(I[0], D1[1]), I[2]),
          np.kron(np.kron(I[0], I[1]), D1[2])][d]
    C2Lp = lambda ax: _nm_interp(xc[ax], legf(0.0), order[ax])

    def ops(lim, sgn):
        idx = fci(d, lim, t0, t1); proj = np.kron(C2Lp(t0), C2Lp(t1))
        SF = sgn * (proj @ (Dn[np.ix_(idx, Ii)] @ G + Dn[np.ix_(idx, Ib)] @ LiftB))
        Mf = sgn * (proj @ Dn[np.ix_(idx, Ii)])
        return SF, Mf
    SF_lo, Mf_lo = ops(lo[d], -1.0); SF_hi, Mf_hi = ops(hi[d], 1.0)
    return dict(SF_lo=SF_lo, SF_hi=SF_hi, legcoords=legc,
                Mforce_lo=Mf_lo, Mforce_hi=Mf_hi, Lii_lu=Lii_lu, Xi=X[Ii])


def SOMS_neumann_solver(px, py, pz, nbx, nby, nbz, gN, Lx=1., Ly=1., Lz=1.,
                        coeffs=None, forcing=None, DtN_type='non-overlapping',
                        pv=None, pl=None, pt=None, return_system=False):
    """
    Solve the pure-Neumann problem  L u = f,  du/dn = g_N  on the tiled cuboid.

    Sii, Sib and the forcing trace ftild are reused unchanged from
    SOMS_solver_sparse; only the boundary rows are built here from a local DtN.

    Parameters
    ----------
    gN : callable  gN(x, y, z, axis, sign) -> outward normal derivative value.
         axis in {0,1,2} is the face-normal direction; sign = -1 (lo face) /
         +1 (hi face) is the outward orientation.
    forcing : callable f(x,y,z), scalar, or None.  Volume source of L u = f.
              When present, the boundary RHS is corrected by the particular
              solution's normal derivative, and the solvability/normalization
              shifts from  oint g_N = 0  to  oint g_N = int f  (handled
              automatically by the min-norm solve).
    DtN_type : 'non-overlapping' (default; single cube per patch, pv = p+2)
               or 'overlapping' (2x1 dominoes; pt = p+2 square, pl = 2p+3 long).

    Returns
    -------
    u : (n_dofs,) solution, normalized to zero mean (solution is unique up to a
        constant).  If return_system: also (A, rhs, XYtot, Ii, Ib, info).
    """
    if coeffs is None:
        coeffs = {'c11': 1., 'c22': 1., 'c33': 1.}
    p = px
    if pv is None: pv = p + 2
    if pt is None: pt = p + 2
    if pl is None: pl = 2 * p + 3
    sx, sy, sz = Lx / nbx, Ly / nby, Lz / nbz; s = [sx, sy, sz]; nb = [nbx, nby, nbz]

    Sii, Sib, ftild, XY, Ii, Ib = SOMS_solver_sparse(
        px, py, pz, nbx, nby, nbz, Lx, Ly, Lz,
        coeffs=coeffs, ct_pde=True, forcing=forcing)
    n = XY.shape[0]
    A = np.zeros((n, n)); rhs = np.zeros(n)
    A[np.ix_(Ii, Ii)] = Sii.toarray(); A[np.ix_(Ii, Ib)] = Sib.toarray(); rhs[Ii] = ftild[Ii]

    key = lambda P: (round(float(P[0]), 9), round(float(P[1]), 9), round(float(P[2]), 9))
    c2i = {key(XY[i]): i for i in range(n)}

    if DtN_type == 'non-overlapping':
        bd = _nm_box_dtn(p, pv, sx, sy, sz, coeffs)
        fk_of = lambda d, lo: {0: ('xL', 'xR'), 1: ('yF', 'yB'), 2: ('zD', 'zU')}[d][0 if lo else 1]
    elif DtN_type == 'overlapping':
        dom = {dd: _nm_domino_dtn(dd, p, pl, pt, s[dd], coeffs) for dd in (0, 1, 2)}
    else:
        raise ValueError("DtN_type must be 'non-overlapping' or 'overlapping'")

    XYt, md, bv, nxy, nyz, nxz, ixv, iyv, izv = global_dofs([nbx, nby, nbz], px, py, pz, Lx, Ly, Lz)
    fsz = {0: nyz, 1: nxz, 2: nxy}; off = 0
    for f in range(len(md)):
        sz_ = fsz[int(md[f])]; rng = np.arange(off, off + sz_); off += sz_
        if not bv[f]:
            continue
        d = int(md[f]); fc = XY[rng]; lo = abs(fc[0, d]) < 1e-9; origin = np.zeros(3)
        if DtN_type == 'non-overlapping':
            for a in range(3):
                origin[a] = (0.0 if lo else (nb[a] - 1) * s[a]) if a == d else np.floor(fc[:, a].mean() / s[a]) * s[a]
            layout = [bd['legcoords'][fk2] for fk2 in _NM_FACES]
            SFm = bd['SF'][fk_of(d, lo)]; Mf = bd['Mforce'][fk_of(d, lo)]
            Lii_lu = bd['Lii_lu']; Xi = bd['Xi']
        else:
            for a in range(3):
                origin[a] = (0.0 if lo else (nb[a] - 2) * s[a]) if a == d else np.floor(fc[:, a].mean() / s[a]) * s[a]
            bdd = dom[d]; layout = bdd['legcoords']
            SFm = bdd['SF_lo'] if lo else bdd['SF_hi']
            Mf = bdd['Mforce_lo'] if lo else bdd['Mforce_hi']
            Lii_lu = bdd['Lii_lu']; Xi = bdd['Xi']
        cols = []
        for lc in layout:
            cols.extend(c2i[key(lc[r] + origin)] for r in range(lc.shape[0]))
        A[np.ix_(rng, np.array(cols))] = SFm
        rb = gN(fc[:, 0], fc[:, 1], fc[:, 2], d, -1.0 if lo else 1.0)
        fvals = _nm_forcing_vals(forcing, Xi + origin)        # particular-solution flux correction
        if fvals is not None:
            rb = rb - Mf @ sla.lu_solve(Lii_lu, fvals)
        rhs[rng] = rb

    # Singular (null space = constant). Min-norm least squares projects the RHS
    # onto the compatible subspace (correct normalization, forcing-aware) and
    # returns the zero-mean representative.
    u, _res, rank, sv = np.linalg.lstsq(A, rhs, rcond=None)
    u = u - u.mean()
    if return_system:
        info = dict(nulldim=n - rank, sv_min=sv[-1], sv_max=sv[0],
                    compat_residual=float(np.linalg.norm(A @ u - rhs)))
        return u, A, rhs, XY, Ii, Ib, info
    return u