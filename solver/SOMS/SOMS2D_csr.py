"""
SOMS in 2D: sparse interior system on Gauss-Legendre edge DOFs.

The 2D analogue of SOMS3D_csr.  The domain [0, Lx] x [0, Ly] is tiled into
nbx x nby boxes of size hx x hy.

Unknowns
    Every box edge carries p open Gauss-Legendre nodes (px on horizontal
    edges, py on vertical edges); the DOFs are the point values u(s_i).  Edge
    endpoints (box corners) carry no DOFs.

Local map of an interior edge e
    D_e is the domino formed by the two boxes sharing e: six boundary segments
    (two end edges, two long sides made of two panels each), each carrying p
    Gauss nodes.  Its Chebyshev grid (endpoints included) has p_cheb = p + 2
    nodes across the merge and n_long = the odd integer nearest
    p_factor * p_cheb along it (p_factor = sqrt(2) by default; odd, so that e
    is a grid line); see cheb_counts.  The map from the Gauss data on the six
    segments to the Gauss data on e is

        S_e = I_c  R_c  solve  E^+

    E     interpolation operator: Chebyshev values on the whole domino
          boundary (corners included) -> the collective 6p Gauss nodes, each
          side through its own Chebyshev interpolant (boundary_interp)
    E^+   its inverse: least squares, Gauss weighted when weighted=True
    solve U = E^+ u on the boundary, U_I = -L_II^{-1} L_IB U_B inside, with L
          the collocated PDE operator on the domino grid
    R_c   restriction to the p + 2 Chebyshev nodes on e
    I_c   interpolation p + 2 Chebyshev -> p Gauss on e (degree p + 1)

Global system
    For every interior edge: u_e - S_e u_{dD_e} = b_e, with b_e = P R_e
    L_II^{-1} f_I.  Solve

        Sii u_i = -Sib u_b + ftild[Ii].

PDE (non-divergence form, real coefficients)

    L u = c11 u_xx + c12 u_xy + c21 u_yx + c22 u_yy + c1 u_x + c2 u_y + c u.

Each coefficient is a scalar or a vectorized callable f(x, y).  Helmholtz
(Delta + k^2) u = 0 is c11 = c22 = 1, c = k^2.
"""

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import numpy.polynomial.chebyshev as chebpoly

try:
    from .SOMS3D_csr import (_cheb_1d, _legendre_1d, _svd_interp)
except ImportError:              # imported as a top-level module
    from SOMS3D_csr import (_cheb_1d, _legendre_1d, _svd_interp)


COEFF_KEYS_2D = ('c11', 'c12', 'c21', 'c22', 'c1', 'c2', 'c')


# ---------------------------------------------------------------------------
# Node counts and 1D interpolation operators
# ---------------------------------------------------------------------------

P_FACTOR = np.sqrt(2.0)


def cheb_counts(p, p_factor=P_FACTOR):
    """
    Domino Chebyshev node counts (endpoints included) for p Gauss nodes per
    segment:  short direction p_cheb = p + 2, long direction n_long = the odd
    integer nearest p_factor * p_cheb (odd -> the interface is a grid line).
    """
    pc = p + 2
    nl = max(2 * int(np.round((p_factor * pc - 1) / 2)) + 1, 3)    # nearest odd
    return pc, nl


def cheb_interp_1d(n, L, t_tgt):
    """Values at the n Cheb-with-endpoints nodes of [0, L] -> values at the
    points t_tgt in [0, L], via the degree n - 1 interpolant.  Shape (len(t_tgt), n)."""
    tc = 2 * _cheb_1d(n, L)[1] / L - 1
    return _svd_interp(chebpoly.chebvander(tc, n - 1),
                       chebpoly.chebvander(2 * np.asarray(t_tgt) / L - 1, n - 1))


def leg_to_cheb_1d(p, scl):
    """p Gauss values on (0, scl) -> p + 2 Cheb-with-endpoints values on
    [0, scl] via the degree p - 1 interpolant.  Shape (p + 2, p).
    (Used for the box reconstruction in box_solutions.)"""
    t_src = 2 * _legendre_1d(p, scl)[0] / scl - 1
    t_tgt = 2 * _cheb_1d(p + 2, scl)[1] / scl - 1
    return _svd_interp(chebpoly.chebvander(t_src, p - 1), chebpoly.chebvander(t_tgt, p - 1))


def cheb_to_leg_1d(p, scl):
    """p + 2 Cheb-with-endpoints values on [0, scl] -> p Gauss values on
    (0, scl): the degree p + 1 interpolant evaluated at the Gauss nodes.
    Shape (p, p + 2)."""
    return cheb_interp_1d(p + 2, scl, _legendre_1d(p, scl)[0])


# ---------------------------------------------------------------------------
# Per-direction domino set-up (geometry + interpolation, no PDE)
# ---------------------------------------------------------------------------

def local_blocks(dir, px, py):
    """
    Column blocks of a local map, in order, as (name, size).

    dir 0 (edge normal to x, domino merged in x):
        L | D0 D1 | U0 U1 | R      L, R vertical end edges; D, U the bottom /
                                    top long sides, panel 0 = smaller x
    dir 1 (edge normal to y, domino merged in y):
        L0 L1 | D | U | R0 R1      D, U horizontal end edges; L, R the left /
                                    right long sides, panel 0 = smaller y
    """
    if dir == 0:
        return [('L', py), ('D0', px), ('D1', px), ('U0', px), ('U1', px), ('R', py)]
    return [('L0', py), ('L1', py), ('D', px), ('U', px), ('R0', py), ('R1', py)]


def boundary_interp(dir, px, py, hx, hy, p_factor=P_FACTOR):
    """
    Interpolation operator E of a domino: Chebyshev values on its whole
    boundary (all nodes on the four sides, corners included, in the order Jb
    of the domino grid) -> the collective Gauss nodes of its six boundary
    segments (in local_blocks order).  Each side's Gauss nodes are evaluated
    from the Chebyshev interpolant on that side; corners are shared by two
    sides.  Also returns the Gauss weights w (one per Gauss node).
    """
    if dir == 0:
        nx, ny = cheb_counts(px, p_factor)[1], cheb_counts(py, p_factor)[0]
        xlim, ylim = 2 * hx, hy
    else:
        nx, ny = cheb_counts(px, p_factor)[0], cheb_counts(py, p_factor)[1]
        xlim, ylim = hx, 2 * hy
    k = lambda ix, iy: ix * ny + iy
    on_b = np.zeros(nx * ny, dtype=bool)
    sides = {'L': k(0, np.arange(ny)), 'R': k(nx - 1, np.arange(ny)),
             'D': k(np.arange(nx), 0), 'U': k(np.arange(nx), ny - 1)}
    for v in sides.values():
        on_b[v] = True
    Jb = np.where(on_b)[0]
    pos = -np.ones(nx * ny, dtype=np.int64); pos[Jb] = np.arange(len(Jb))

    xleg, wx = _legendre_1d(px, hx)
    yleg, wy = _legendre_1d(py, hy)
    blocks = local_blocks(dir, px, py)
    starts = np.concatenate([[0], np.cumsum([s for _, s in blocks])])
    col = {name: np.arange(starts[i], starts[i + 1]) for i, (name, _) in enumerate(blocks)}
    E = np.zeros((starts[-1], len(Jb)))
    w = np.zeros(starts[-1])

    def side(name, n, L, segs):
        """segs: list of (block, Gauss points on [0, L], weights)."""
        cols = pos[sides[name]]
        for blk, t, wt in segs:
            E[np.ix_(col[blk], cols)] = cheb_interp_1d(n, L, t)
            w[col[blk]] = wt

    if dir == 0:
        side('L', ny, ylim, [('L', yleg, wy)])
        side('R', ny, ylim, [('R', yleg, wy)])
        side('D', nx, xlim, [('D0', xleg, wx), ('D1', hx + xleg, wx)])
        side('U', nx, xlim, [('U0', xleg, wx), ('U1', hx + xleg, wx)])
    else:
        side('L', ny, ylim, [('L0', yleg, wy), ('L1', hy + yleg, wy)])
        side('R', ny, ylim, [('R0', yleg, wy), ('R1', hy + yleg, wy)])
        side('D', nx, xlim, [('D', xleg, wx)])
        side('U', nx, xlim, [('U', xleg, wx)])
    return E, w, Jb


def precompute_local(dir, px, py, hx, hy, weighted=True, p_factor=P_FACTOR):
    """
    Domino grid, derivative matrices, boundary lift B, centerline rows and the
    output interpolation P for one direction.  Depends on geometry only.

    Grid ordering: x outer, y inner (node (ix, iy) has index ix*ny + iy).

    B = E^+ (rows on the domino boundary nodes, zero elsewhere): the inverse of
    the boundary interpolation operator E of boundary_interp, i.e. the
    least-squares solution of E v = u_Gauss, Gauss weighted when weighted=True
    (minimum-norm if E is rank deficient, which happens once
    n_long > 2p).
    """
    if dir == 0:
        Dx, xg = _cheb_1d(cheb_counts(px, p_factor)[1], 2 * hx)
        Dy, yg = _cheb_1d(cheb_counts(py, p_factor)[0], hy)
        center = hx
    else:
        Dx, xg = _cheb_1d(cheb_counts(px, p_factor)[0], hx)
        Dy, yg = _cheb_1d(cheb_counts(py, p_factor)[1], 2 * hy)
        center = hy

    nx, ny = len(xg), len(yg)
    N = nx * ny
    X = np.kron(xg, np.ones(ny))
    Y = np.kron(np.ones(nx), yg)
    k = lambda ix, iy: ix * ny + iy

    Dx2 = np.kron(Dx, np.eye(ny))
    Dy2 = np.kron(np.eye(nx), Dy)
    D1 = [Dx2, Dy2]
    D2 = {(0, 0): Dx2 @ Dx2, (0, 1): Dx2 @ Dy2,
          (1, 0): Dy2 @ Dx2, (1, 1): Dy2 @ Dy2}

    E, w, Jb = boundary_interp(dir, px, py, hx, hy, p_factor)
    sw = np.sqrt(w) if weighted else np.ones_like(w)
    U_, sv, Vt = np.linalg.svd(sw[:, None] * E, full_matrices=False)
    keep = sv > 1e-14 * sv[0]
    B = np.zeros((N, E.shape[0]))
    B[Jb] = (Vt[keep].T / sv[keep]) @ U_[:, keep].T * sw[None, :]     # E^+ (weighted)

    if dir == 0:
        ic = (nx - 1) // 2
        assert abs(xg[ic] - center) < 1e-12
        rows_c = k(ic, np.arange(ny))
        P = cheb_to_leg_1d(py, hy)                            # (py, py+2)
    else:
        ic = (ny - 1) // 2
        assert abs(yg[ic] - center) < 1e-12
        rows_c = k(np.arange(nx), ic)
        P = cheb_to_leg_1d(px, hx)                            # (px, px+2)

    on_bdry = np.zeros(N, dtype=bool); on_bdry[Jb] = True
    I = np.where(~on_bdry)[0]

    return {'dir': dir, 'X': X, 'Y': Y, 'N': N, 'I': I, 'D1': D1, 'D2': D2,
            'B': B, 'rows_c': rows_c, 'P': P, 'blocks': local_blocks(dir, px, py),
            'E': E, 'rank_E': int(keep.sum()), 'cond_E': float(sv[0] / sv[keep][-1])}


# ---------------------------------------------------------------------------
# Local map
# ---------------------------------------------------------------------------

_DECODE = {'c': (0,), 'c1': (1, 0), 'c2': (1, 1),
           'c11': (2, 0, 0), 'c12': (2, 0, 1), 'c21': (2, 1, 0), 'c22': (2, 1, 1)}


def _sample(v, x, y):
    if callable(v):
        return np.broadcast_to(np.asarray(v(x, y), dtype=float), x.shape)
    return float(v)


def assemble_L(loc, coeffs, origin):
    """Collocated operator on the domino grid (origin = lower-left corner)."""
    x = loc['X'] + origin[0]
    y = loc['Y'] + origin[1]
    N = loc['N']
    L = np.zeros((N, N))
    for key, v in coeffs.items():
        if key not in _DECODE:
            raise KeyError("unknown 2D SOMS coefficient %r; valid keys: %s"
                           % (key, ", ".join(COEFF_KEYS_2D)))
        if not callable(v) and v == 0.0:
            continue
        c = _sample(v, x, y)
        code = _DECODE[key]
        if code[0] == 0:
            L[np.arange(N), np.arange(N)] += c
        else:
            D = loc['D1'][code[1]] if code[0] == 1 else loc['D2'][(code[1], code[2])]
            L += (c[:, None] * D) if np.ndim(c) else c * D
    return L


def forcing_trace(loc, Lii_lu, origin, forcing):
    """b_e = P R_e L_II^{-1} f_I  (zero rim values)."""
    if forcing is None:
        return None
    I = loc['I']
    f = _sample(forcing, loc['X'][I] + origin[0], loc['Y'][I] + origin[1])
    f = np.broadcast_to(np.asarray(f, dtype=float), (len(I),))
    if not np.any(f):
        return None
    u = np.zeros(loc['N'])
    u[I] = sla.lu_solve(Lii_lu, f)
    return loc['P'] @ u[loc['rows_c']]


def local_S(loc, coeffs, origin=(0., 0.), forcing=None):
    """
    Local map S_e (Gauss data on the six surrounding segments, in the order of
    local_blocks -> Gauss data on e), the forcing trace b_e (or None), and the
    LU factors of L_II.
    """
    L = assemble_L(loc, coeffs, origin)
    I, B = loc['I'], loc['B']
    Lii_lu = sla.lu_factor(L[np.ix_(I, I)])
    U = B.copy()
    U[I, :] = -sla.lu_solve(Lii_lu, L[I, :] @ B)
    S = loc['P'] @ U[loc['rows_c'], :]
    return S, forcing_trace(loc, Lii_lu, origin, forcing), Lii_lu


# ---------------------------------------------------------------------------
# Batched local maps (torch): same arithmetic as local_S, for many dominoes
# of one direction at once
# ---------------------------------------------------------------------------

def _coef_batch(v, x, y):
    """Coefficient on a (b, N) batch of points: scalar or (b, N) float64 array."""
    if callable(v):
        return np.array(np.broadcast_to(np.asarray(v(x.ravel(), y.ravel()), dtype=float),
                                        (x.size,)).reshape(x.shape))
    return float(v)


def local_S_batched(loc, coeffs, origins, forcing=None, device='cpu', chunk=256):
    """
    Local maps of a batch of dominoes of one direction, translated by
    `origins` (E, 2).  For each domino: L = sum_k c_k(x) D_k on its grid,
    then (one batched LU solve per chunk)

        U = B,  U_I = -L_II^{-1} L_I. B,   S = P U[rows_c],
        b = P R_e (L_II^{-1} f_I)          (forcing; rim values zero)

    exactly as local_S / forcing_trace.  Returns S (E, n_out, nsrc) and b
    (E, n_out) or None, as numpy arrays.
    """
    import torch
    dt = torch.float64
    dev = torch.device(device)
    origins = np.asarray(origins, dtype=float).reshape(-1, 2)
    E = origins.shape[0]

    I = torch.as_tensor(loc['I'], device=dev)
    rows_c = torch.as_tensor(loc['rows_c'], device=dev)
    Bt = torch.as_tensor(loc['B'], dtype=dt, device=dev)                 # (N, nsrc)
    Pt = torch.as_tensor(loc['P'], dtype=dt, device=dev)                 # (n_out, n_c)
    N, nsrc = Bt.shape
    nI = I.shape[0]
    D1 = [torch.as_tensor(D, dtype=dt, device=dev) for D in loc['D1']]
    D2 = {k: torch.as_tensor(D, dtype=dt, device=dev) for k, D in loc['D2'].items()}
    diag = torch.arange(N, device=dev)

    terms = []
    for key, v in coeffs.items():
        if key not in _DECODE:
            raise KeyError("unknown 2D SOMS coefficient %r; valid keys: %s"
                           % (key, ", ".join(COEFF_KEYS_2D)))
        if not callable(v) and v == 0.0:
            continue
        code = _DECODE[key]
        D = None if code[0] == 0 else (D1[code[1]] if code[0] == 1 else D2[(code[1], code[2])])
        terms.append((v, D))

    S_out = np.empty((E, Pt.shape[0], nsrc))
    b_out = np.zeros((E, Pt.shape[0])) if forcing is not None else None

    for a in range(0, E, chunk):
        o = origins[a:a + chunk]
        nb_ = o.shape[0]
        x = loc['X'][None, :] + o[:, 0:1]                                 # (b, N)
        y = loc['Y'][None, :] + o[:, 1:2]

        L = torch.zeros(nb_, N, N, dtype=dt, device=dev)
        for v, D in terms:
            c = _coef_batch(v, x, y)
            if D is None:
                ct = c if np.ndim(c) == 0 else torch.as_tensor(c, dtype=dt, device=dev)
                L[:, diag, diag] += ct
            elif np.ndim(c) == 0:
                L += c * D
            else:
                L += torch.as_tensor(c, dtype=dt, device=dev)[:, :, None] * D

        LI = L[:, I, :]                                                   # (b, nI, N)
        Lii = LI[:, :, I]                                                 # (b, nI, nI)
        rhs = -(LI @ Bt)                                                  # (b, nI, nsrc)
        if forcing is not None:
            f = _coef_batch(forcing, x[:, loc['I']], y[:, loc['I']])
            f = np.broadcast_to(np.asarray(f, dtype=float), (nb_, nI))
            rhs = torch.cat([rhs, torch.as_tensor(np.array(f), dtype=dt,
                                                  device=dev)[:, :, None]], dim=2)
        sol = torch.linalg.solve(Lii, rhs)                                # batched LU

        U = Bt.unsqueeze(0).expand(nb_, N, nsrc).clone()
        U[:, I, :] = sol[:, :, :nsrc]
        S_out[a:a + nb_] = (Pt @ U[:, rows_c, :]).cpu().numpy()
        if forcing is not None:
            up = torch.zeros(nb_, N, dtype=dt, device=dev)
            up[:, I] = sol[:, :, nsrc]
            b_out[a:a + nb_] = (up[:, rows_c] @ Pt.T).cpu().numpy()
    if b_out is not None and not np.any(b_out):
        b_out = None
    return S_out, b_out


# ---------------------------------------------------------------------------
# Global DOFs
# ---------------------------------------------------------------------------

def global_dofs(nbx, nby, px, py, Lx, Ly):
    """
    DOF coordinates and edge bookkeeping.

    Ordering (as in the 3D code, slab by slab in x): for indx = 0..nbx the
    vertical edges at x = indx*hx (bottom to top), then, if indx < nbx, the
    horizontal edges of box column indx (bottom to top).

    Returns XYtot, vert, hor, edges, where vert[i, j] / hor[i, j] are the DOF
    offsets of vertical edge (x = i hx, y in [j hy, (j+1) hy]) and horizontal
    edge (y = j hy, x in [i hx, (i+1) hx]), and edges is a list of
    (dir, i, j, offset, ndofs, on_boundary).
    """
    hx, hy = Lx / nbx, Ly / nby
    xleg = _legendre_1d(px, hx)[0]
    yleg = _legendre_1d(py, hy)[0]

    vert = -np.ones((nbx + 1, nby), dtype=np.int64)
    hor = -np.ones((nbx, nby + 1), dtype=np.int64)
    edges, pts = [], []
    off = 0
    for i in range(nbx + 1):
        for j in range(nby):
            vert[i, j] = off
            pts.append(np.column_stack([np.full(py, i * hx), j * hy + yleg]))
            edges.append((0, i, j, off, py, i == 0 or i == nbx))
            off += py
        if i < nbx:
            for j in range(nby + 1):
                hor[i, j] = off
                pts.append(np.column_stack([i * hx + xleg, np.full(px, j * hy)]))
                edges.append((1, i, j, off, px, j == 0 or j == nby))
                off += px
    return np.vstack(pts), vert, hor, edges


def box_solutions(px, py, nbx, nby, u, Lx=1., Ly=1., coeffs=None, forcing=None,
                  chunk=256):
    """
    Volume solution from the skeleton values u (length n_dofs, global_dofs
    ordering, boundary values included): on every box a Dirichlet solve on
    its (px + 2) x (py + 2) Cheb-with-endpoints grid, with boundary values
    lifted from the Gauss values of its four edges by the degree p - 1
    interpolant (corners from the vertical edges).

    Returns XX (nbox * N, 2) and U (nbox * N,), boxes ordered i outer, j inner,
    grid points x outer, y inner.
    """
    if coeffs is None:
        coeffs = {'c11': 1., 'c22': 1.}
    hx, hy = Lx / nbx, Ly / nby
    Dx, xg = _cheb_1d(px + 2, hx)
    Dy, yg = _cheb_1d(py + 2, hy)
    nx, ny = len(xg), len(yg)
    N = nx * ny
    Xl = np.kron(xg, np.ones(ny)); Yl = np.kron(np.ones(nx), yg)
    Dx2 = np.kron(Dx, np.eye(ny)); Dy2 = np.kron(np.eye(nx), Dy)
    loc = {'X': Xl, 'Y': Yl, 'N': N, 'D1': [Dx2, Dy2],
           'D2': {(0, 0): Dx2 @ Dx2, (0, 1): Dx2 @ Dy2,
                  (1, 0): Dy2 @ Dx2, (1, 1): Dy2 @ Dy2}}
    k = lambda ix, iy: ix * ny + iy
    iy_all, ix_mid = np.arange(ny), np.arange(1, nx - 1)
    on_b = np.zeros(N, dtype=bool)
    on_b[k(0, iy_all)] = on_b[k(nx - 1, iy_all)] = True
    on_b[k(ix_mid, 0)] = on_b[k(ix_mid, ny - 1)] = True
    I, J = np.where(~on_b)[0], np.where(on_b)[0]

    _, vert, hor, _ = global_dofs(nbx, nby, px, py, Lx, Ly)
    ii, jj = np.meshgrid(np.arange(nbx), np.arange(nby), indexing='ij')
    ii, jj = ii.ravel(), jj.ravel()
    gx = lambda off: u[off[:, None] + np.arange(px)]       # (nbox, px)
    gy = lambda off: u[off[:, None] + np.arange(py)]       # (nbox, py)
    Ex, Ey = leg_to_cheb_1d(px, hx), leg_to_cheb_1d(py, hy)
    Ub = np.zeros((len(ii), N))
    Ub[:, k(0, iy_all)] = gy(vert[ii, jj]) @ Ey.T
    Ub[:, k(nx - 1, iy_all)] = gy(vert[ii + 1, jj]) @ Ey.T
    Ub[:, k(ix_mid, 0)] = (gx(hor[ii, jj]) @ Ex.T)[:, ix_mid]
    Ub[:, k(ix_mid, ny - 1)] = (gx(hor[ii, jj + 1]) @ Ex.T)[:, ix_mid]

    origins = np.column_stack([ii * hx, jj * hy])
    U = Ub.copy()
    const = not any(callable(v) for v in coeffs.values()) and not callable(forcing)
    for a in range(0, len(ii), chunk):
        sl = slice(a, a + chunk)
        if const:
            L = assemble_L(loc, coeffs, (0., 0.))
            rhs = -(L[np.ix_(I, J)] @ Ub[sl][:, J].T)
            if forcing is not None:
                rhs += float(forcing)
            U[sl, I] = np.linalg.solve(L[np.ix_(I, I)], rhs).T
        else:
            Ls = np.stack([assemble_L(loc, coeffs, o) for o in origins[sl]])
            rhs = -np.einsum('bij,bj->bi', Ls[:, I][:, :, J], Ub[sl][:, J])
            if forcing is not None:
                for t, o in enumerate(origins[sl]):
                    rhs[t] += np.broadcast_to(np.asarray(
                        _sample(forcing, Xl[I] + o[0], Yl[I] + o[1]), dtype=float), (len(I),))
            U[sl, I] = np.linalg.solve(Ls[:, I][:, :, I], rhs[:, :, None])[:, :, 0]
    XX = np.stack([origins[:, None, 0] + Xl[None, :], origins[:, None, 1] + Yl[None, :]], axis=-1)
    return XX.reshape(-1, 2), U.ravel()


def _sources(dir, i, j, vert, hor, px, py):
    """Global DOF indices of a domino's surrounding segments, local_blocks order."""
    V = lambda a, b: np.arange(vert[a, b], vert[a, b] + py)
    H = lambda a, b: np.arange(hor[a, b], hor[a, b] + px)
    if dir == 0:     # vertical edge (i, j): domino = boxes (i-1, j), (i, j)
        return np.concatenate([V(i - 1, j), H(i - 1, j), H(i, j),
                               H(i - 1, j + 1), H(i, j + 1), V(i + 1, j)])
    # horizontal edge (i, j): domino = boxes (i, j-1), (i, j)
    return np.concatenate([V(i, j - 1), V(i, j), H(i, j - 1),
                           H(i, j + 1), V(i + 1, j - 1), V(i + 1, j)])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def SOMS_solver_sparse(px, py, nbx, nby, Lx=1., Ly=1., coeffs=None,
                       ct_pde=True, forcing=None, weighted=True, dbg=0,
                       p_factor=P_FACTOR,
                       device='cpu', chunk=256):
    """
    Build the 2D SOMS system on [0, Lx] x [0, Ly] with nbx x nby boxes and
    px (py) Gauss-Legendre DOFs per horizontal (vertical) edge.

    coeffs   : dict with keys among 'c11','c12','c21','c22','c1','c2','c';
               scalars or vectorized callables f(x, y).  Default: Laplace.
    ct_pde   : constant coefficients -> one local map per direction.  Set
               False for variable coefficients: one local map per edge,
               computed in batched torch operations (local_S_batched).
    device, chunk : torch device and batch size for the ct_pde=False path.
    forcing  : f(x, y), scalar or None, right-hand side of L u = f.
    weighted : the lift E^+ is the Gauss-weighted (L^2) least-squares inverse
               of the boundary interpolation (default); False = unweighted.
    p_factor : long-direction factor (default sqrt(2)): the domino grid has
               n_long ~ p_factor * (p + 2) Chebyshev nodes along the merge
               (see cheb_counts).

    Returns Sii, Sib (csr), ftild (n_dofs,), XYtot (n_dofs, 2), Ii, Ib.
    Solve  Sii u_i = -Sib u_b + ftild[Ii].
    """
    if coeffs is None:
        coeffs = {'c11': 1., 'c22': 1.}
    if ct_pde and any(callable(v) for v in coeffs.values()):
        raise ValueError("callable coefficients need ct_pde=False")

    hx, hy = Lx / nbx, Ly / nby
    locs = [precompute_local(d, px, py, hx, hy, weighted, p_factor) for d in (0, 1)]

    if ct_pde:
        S_ct = [local_S(locs[d], coeffs)[0::2] for d in (0, 1)]   # (S, lu)

    XYtot, vert, hor, edges = global_dofs(nbx, nby, px, py, Lx, Ly)
    n_dofs = XYtot.shape[0]

    is_b = np.zeros(n_dofs, dtype=bool)
    for (_, _, _, off, n, on_b) in edges:
        is_b[off:off + n] = on_b
    Ib = np.where(is_b)[0]
    Ii = np.where(~is_b)[0]
    g2i = -np.ones(n_dofs, dtype=np.int64); g2i[Ii] = np.arange(len(Ii))
    g2b = -np.ones(n_dofs, dtype=np.int64); g2b[Ib] = np.arange(len(Ib))

    origin_of = lambda d, i, j: ((i - 1) * hx, j * hy) if d == 0 else (i * hx, (j - 1) * hy)
    if not ct_pde:
        # all local maps of each direction in batched torch operations
        S_vc, b_vc, pos = [None, None], [None, None], {}
        for d in (0, 1):
            ed = [e for e in edges if e[0] == d and not e[5]]
            for k, e in enumerate(ed):
                pos[e[3]] = k
            if ed:
                S_vc[d], b_vc[d] = local_S_batched(
                    locs[d], coeffs, [origin_of(d, e[1], e[2]) for e in ed],
                    forcing, device=device, chunk=chunk)

    ftild = np.zeros(n_dofs)
    ri, ci, vi, rb, cb, vb = [], [], [], [], [], []
    for (d, i, j, off, n, on_b) in edges:
        if on_b:
            continue
        origin = origin_of(d, i, j)
        if ct_pde:
            S, lu = S_ct[d]
            b = forcing_trace(locs[d], lu, origin, forcing)
        else:
            S = S_vc[d][pos[off]]
            b = None if b_vc[d] is None else b_vc[d][pos[off]]
        tgt = np.arange(off, off + n)
        src = _sources(d, i, j, vert, hor, px, py)
        rows = g2i[tgt]
        m_i = g2i[src] >= 0
        ri += [rows, np.repeat(rows, m_i.sum())]
        ci += [rows, np.tile(g2i[src[m_i]], n)]
        vi += [np.ones(n), -S[:, m_i].ravel()]
        rb.append(np.repeat(rows, (~m_i).sum()))
        cb.append(np.tile(g2b[src[~m_i]], n))
        vb.append(-S[:, ~m_i].ravel())
        if b is not None:
            ftild[tgt] += b

    cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    Sii = sp.csr_matrix((cat(vi, float), (cat(ri, np.int64), cat(ci, np.int64))),
                        shape=(len(Ii), len(Ii)))
    Sib = sp.csr_matrix((cat(vb, float), (cat(rb, np.int64), cat(cb, np.int64))),
                        shape=(len(Ii), len(Ib)))
    if dbg > 0:
        print(f"SOMS2D: n_dofs = {n_dofs}, n_ii = {len(Ii)}, n_ib = {len(Ib)}, "
              f"p_factor = {p_factor:g}, n_long = ({cheb_counts(px, p_factor)[1]}, {cheb_counts(py, p_factor)[1]}), "
              f"weighted = {weighted}")
    return Sii, Sib, ftild, XYtot, Ii, Ib
