# =============================================================================
# slice_nonhydrostatic_timestep.py
#
# Nonhydrostatic pressure projection on a 2D x-z slice, in SslabLU. Step 1 of
# the nonhydrostatic-pressure effort: flat bottom, periodic in x, linear
# dynamics, exact-solution tests. Built on the structure of
# channel_barotropic_timestep.py (SlabSolve / cached leaf path / gate / one
# factorization reused by every step); SlabSolve here is a trimmed copy of that
# script's class, with one leaf factorization for all leaves (the operator has
# constant coefficients).
#
# EQUATIONS. Linear Boussinesq, kinematic pressure p [m^2/s^2], buoyancy b:
#
#     u_t = -p_x,    w_t = -p_z + b,    b_t = -N^2 w,    u_x + w_z = 0
#
# on 0 < x < L (periodic), -H < z < 0, with w = 0 on the flat bottom and a
# Dirichlet pressure on top (p = g eta for a linearized free surface,
# eta_t = w; or p = 0, a pressure-release surface).
#
# PROJECTION. Nondimensional coordinates x' = x/L, z' = (z + H)/H on the unit
# square, delta = H/L. One step:
#
#     u* = u^n,   w* = w^n + dt b
#     -delta^2 phi_x'x' - phi_z'z' = -(delta u*_x' + w*_z')       phi = p dt / H
#          phi          = (dt/H) g eta     on the top    (Dirichlet)
#          d phi / dn   = n_z w*           on the bottom (Neumann, n_z = -1)
#     u^{n+1} = u* - delta phi_x',   w^{n+1} = w* - phi_z'
#     b <- b - dt N^2 w^{n+1},   eta <- eta + dt w^{n+1}(top)
#
# HYDROSTATIC PRESSURE SPLIT (SSLABLU_SPLIT=1, default). In a thin domain the
# pressure is nearly hydrostatic, so w = w* - phi_z' is a small difference of
# large numbers and the leaf-interior divergence degrades like 1/delta^2. With
#
#     phi = phi_s + phi_h + phi_nh,    phi_s = (dt/H) g eta      at every depth,
#                                      d(phi_h)/dz' = dt b,  phi_h = 0 on top
#
# (p = g eta + p_h + p_nh, p_h = -int_z^0 b dz), the step becomes
#
#     u** = u^n - delta d(phi_s + phi_h)/dx'
#     w** = w^n + dt b - d(phi_h)/dz'        (= w^n up to the truncation error
#                                             of the vertical integration)
#     -delta^2 phi_nh,x'x' - phi_nh,z'z' = -(delta u**_x' + w**_z'),
#          phi_nh = 0 on top,   d phi_nh / dn = n_z w** on the bottom
#     u^{n+1} = u** - delta phi_nh,x',   w^{n+1} = w** - phi_nh,z'
#
# Same operator and factorization; only the data change. phi_s is used in the
# surface case, phi_h whenever N2 > 0. Both must be single-valued where leaves
# meet, or the pressure jumps across leaf x-edges (with a 1/delta^2 weight):
#   * eta is known on the top nodes of each leaf, without the leaf corners, so
#     phi_s needs a value at the leaf vertices: the mean of the adjacent
#     leaves' extrapolations (SliceModel.surface_fields).
#   * phi_h is integrated down each column of leaf nodes (exact for the
#     Chebyshev interpolant of b; continuous across leaf z-edges by
#     construction). On a leaf x-edge the leaves' copies of b differ slightly,
#     so phi_h there is the mean over the leaves sharing the edge
#     (SliceModel.hydrostatic_fields).
#   * leaf corners are not dofs: there phi_s + phi_h is filled by the same
#     extrapolation as phi_nh (fix_corners), which makes the split and unsplit
#     forms the same discretization, differing only in round-off.
#   * the x-derivatives are taken leaf by leaf, so u** is continuous across
#     leaf x-edges only to the accuracy of that derivative. See LEAF-EDGE DATA
#     for why u still is, to round-off.
#
# LEAF-EDGE DATA. A skeleton row of the slab system is the sum of the outward
# d phi/dn of the leaves sharing the node. Its right-hand side is the sum of
# their outward n . (u*/delta, w*) (SlabSolve.normal_flux): n_z w* on the
# bottom, and on an internal leaf edge the JUMP of the normal predictor
# velocity. The projected normal velocity is then continuous across every leaf
# edge to round-off whatever the predictor's jump. (With zero edge data the
# jump of u** would pass into u unchanged and accumulate: at delta = 0.005 that
# version blew up within one wave period.)
#
# The operator does NOT depend on dt (unlike the screened barotropic operator),
# so one S-map assembly and one factorization serve every dt: the
# dt-convergence study reuses them.
#
# TIME LEVELS (SSLABLU_STAGGER=1, default). Velocities live at t_n, and b, eta
# and the pressure at t_n + dt/2: the update above is then leapfrog
# (Stormer-Verlet), second order, with no extra solves. b and eta are
# initialized at dt/2 from the exact solution. SSLABLU_STAGGER=0 puts
# everything at t_n: the same update read as symplectic Euler, first order.
# The free surface is EXPLICIT (needs omega_max dt < 2 for the fastest
# surface mode the grid carries): an implicit free surface is a Robin
# condition on phi, which hpsalt does not have.
#
# WHAT IS DISCRETELY DIVERGENCE-FREE. The leaf second-derivative matrices are
# the squares of the first-derivative ones (D11 = D1 D1, checked at setup), and
# the leaf equation is collocated at the leaf-interior nodes, so the projected
# velocity has delta u_x' + w_z' = 0 at every leaf-INTERIOR node to round-off.
# On leaf edges the equation is continuity of the normal derivative of phi, so
# the normal velocity is continuous across leaf edges to round-off, but the
# divergence at edge nodes is only spectrally small (the tangential derivative
# there uses leaf-corner values, which are not dofs). Each step reports all of
# these separately. The edge-node divergence is a truncation error: it grows
# as delta shrinks with or without the surface pressure split, and falls with p.
#
# CASES (SSLABLU_CASE), both with exact solutions, theta = k x - omega t:
#   surface   surface gravity wave, N = 0, free surface on top:
#               eta = A cos(theta),  p = g A C(z) cos(theta),
#               u = (g A k / omega) C(z) cos(theta),
#               w = (g A k / omega) S(z) sin(theta),
#               C = cosh(k(z+H))/cosh(kH),  S = sinh(k(z+H))/cosh(kH),
#               omega^2 = g k tanh(kH)        (hydrostatic would give g k^2 H)
#   internal  internal wave, uniform N, pressure-release top (p = 0):
#               w = W sin(m(z+H)) cos(theta),  u = -(W m/k) cos(m(z+H)) sin(theta),
#               p = -(W m omega/k^2) cos(m(z+H)) sin(theta),
#               b = (N^2 W/omega) sin(m(z+H)) sin(theta),
#               m = (j + 1/2) pi / H,  omega^2 = N^2 k^2/(k^2 + m^2)
#
# S-MAP DECAY. For a thin domain the coupling between neighboring interfaces
# should decay like the lowest vertical mode: |S| ~ 1/(2 cosh(pi/(2 N delta)))
# (interface spacing L/N against depth H, Dirichlet top, Neumann bottom). The
# setup block prints the measured 2-norm and numerical ranks of one S block
# next to this prediction.
#
# Tests / outputs:
#   GATE    manufactured cubic on one double slab (x faces and top Dirichlet,
#           bottom Neumann): derivative matrices, skeleton body rhs,
#           reconstruction, discrete bottom flux.
#   RUN     NSTEPS steps over SSLABLU_PERIODS wave periods; per-step errors
#           against the exact solution and divergence diagnostics.
#   DTCONV  SSLABLU_DTCONV levels (default 3): the same run at dt, dt/2, dt/4
#           with the same factorization; observed order from the final errors.
#
#   All outputs go to
#     run_sslablu_slice_<case>_p<p>_N<N>_pan<npan_x>x<npan_z>_delta<delta>[_rk<RK>]_<solver>_nsteps<NSTEPS>[_nostagger][_nosplit]/
#   slice_timestep_diag.csv          per-step diagnostics
#   slice_timestep_dtconv.csv        dt-convergence table
#   slice_timestep_fields.png        final p, u, w and their errors
#   slice_timestep_diagnostics.png   errors, divergence by node class, timings
#
# Environment overrides:
#   SSLABLU_CASE       surface | internal                      (default surface)
#   SSLABLU_N          slabs / interfaces                      (default 8)
#   SSLABLU_P          polynomial order p, p_disc = p + 2      (default 10)
#   SSLABLU_NPAN_X     x-panels per double slab, EVEN          (default 4)
#   SSLABLU_NPAN_Z     z-panels over the depth                 (default 4)
#   SSLABLU_DELTA      aspect ratio H / L                      (default 0.1)
#   SSLABLU_DEPTH      H [m]                                   (default 100)
#   SSLABLU_MODE_X     wavelengths in L                        (default 2)
#   SSLABLU_MODE_Z     internal wave vertical mode index j     (default 0)
#   SSLABLU_N2         buoyancy frequency squared [1/s^2]      (default 1e-4)
#   SSLABLU_PERIODS    run length in wave periods              (default 1)
#   SSLABLU_NSTEPS     steps for the run                       (default 200)
#   SSLABLU_DTCONV     dt-halving levels, 0 = off              (default 3)
#   SSLABLU_STAGGER    1 = b, eta, p at half steps (see above) (default 1)
#   SSLABLU_SPLIT      1 = hydrostatic pressure split          (default 1)
#   SSLABLU_RK         HBS rank for S-maps; 0 = dense          (default 0)
#   SSLABLU_SOLVER     rb | rbhbs (N a power of 2) | thomas    (default rb)
#   SSLABLU_RB_RK      rbhbs SOLVER rank (not SSLABLU_RK, the ASSEMBLER rank)
#   SSLABLU_RNG_SEED   seed for the randomized HBS sketches    (default 0)
#
# Not here yet: GPU leaf ops, advection / viscosity, topography (needs
# Neumann rows on mapped geometry in hpsmultidomain), implicit free surface.
# =============================================================================

import io
import os
import sys
import time
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.double)

try:
    import solver.hpsmultidomain.hpsmultidomain.pdo as pdo
except ImportError:
    _HPSMULTIDOMAIN_ROOT = Path(__file__).resolve().parent / "solver" / "hpsmultidomain"
    if str(_HPSMULTIDOMAIN_ROOT) not in sys.path:
        sys.path.insert(0, str(_HPSMULTIDOMAIN_ROOT))
    import hpsmultidomain.pdo as pdo

import solver.solver as solverWrap
import hpsmultidomain.hps_parallel_leaf_ops as leaf_ops
import matAssembly.matAssembler as mA
import multislab.oms as oms
import multislab.omsdirectsolve as omsdirectsolve
# NOT the same module as multislab.omsdirectsolve: this one has the solver classes
from direct_solve.omsdirectsolve import RedBlackSolver

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CPU = torch.device('cpu')


################################################################
#
#   SET-UP
#
################################################################

CASE = os.environ.get("SSLABLU_CASE", "surface").lower()
if CASE not in ("surface", "internal"):
    raise ValueError("SSLABLU_CASE must be 'surface' or 'internal', got %r" % CASE)

N       = int(os.environ.get("SSLABLU_N", "8"))
p       = int(os.environ.get("SSLABLU_P", "10"))
npan_x  = int(os.environ.get("SSLABLU_NPAN_X", "4"))
npan_z  = int(os.environ.get("SSLABLU_NPAN_Z", "4"))
DELTA   = float(os.environ.get("SSLABLU_DELTA", "0.1"))     # H / L
DEPTH   = float(os.environ.get("SSLABLU_DEPTH", "100.0"))   # H [m]
LENGTH  = DEPTH / DELTA                                     # L [m]
GRAV    = 9.81
MODE_X  = int(os.environ.get("SSLABLU_MODE_X", "2"))
MODE_Z  = int(os.environ.get("SSLABLU_MODE_Z", "0"))
N2      = float(os.environ.get("SSLABLU_N2", "1.0e-4")) if CASE == "internal" else 0.0
PERIODS = float(os.environ.get("SSLABLU_PERIODS", "1"))
NSTEPS  = int(os.environ.get("SSLABLU_NSTEPS", "200"))
DTCONV  = int(os.environ.get("SSLABLU_DTCONV", "3"))
STAGGER = os.environ.get("SSLABLU_STAGGER", "1") != "0"
RK      = int(os.environ.get("SSLABLU_RK", "0"))            # ASSEMBLER rank; 0 = dense
SOLVER  = os.environ.get("SSLABLU_SOLVER", "rb").lower()
RB_RK   = int(os.environ.get("SSLABLU_RB_RK", str(p)))      # rbhbs SOLVER rank (not RK)
RNG_SEED = int(os.environ.get("SSLABLU_RNG_SEED", "0"))
FREE_SURFACE = CASE == "surface"
# hydrostatic pressure split: surface part (free surface) and buoyancy part
# (N2 > 0); see HYDROSTATIC PRESSURE SPLIT
SPLIT = os.environ.get("SSLABLU_SPLIT", "1") != "0"

if npan_x % 2:
    raise ValueError("SSLABLU_NPAN_X must be even (the interface is a panel edge)")
if SOLVER not in ("rb", "rbhbs", "thomas"):
    raise ValueError("SSLABLU_SOLVER must be 'rb', 'rbhbs' or 'thomas', got %r" % SOLVER)
if SOLVER in ("rb", "rbhbs") and (N < 2 or N & (N - 1)):
    raise ValueError("red-black needs N = power of 2 slabs, got N = %d "
                     "(or set SSLABLU_SOLVER=thomas)" % N)
if SOLVER == "rbhbs" and RK <= 0:
    raise ValueError("SSLABLU_SOLVER=rbhbs needs HBS-compressed S-maps: set SSLABLU_RK > 0")
np.random.seed(RNG_SEED)
torch.manual_seed(RNG_SEED)
if SOLVER == "rbhbs":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        import direct_solve.omsdirectsolveHBS as omsdirectsolveHBS

GATE_TOL = 1.0e-8

# ---- exact solutions ---------------------------------------------------------
KX = 2.0 * np.pi * MODE_X / LENGTH                  # [1/m]
if CASE == "surface":
    AMP = 0.1                                       # eta amplitude [m]
    OMEGA = np.sqrt(GRAV * KX * np.tanh(KX * DEPTH))
    OMEGA_HYDRO = KX * np.sqrt(GRAV * DEPTH)        # what a hydrostatic model gives
else:
    AMP = 0.01                                      # w amplitude [m/s]
    MZ = (MODE_Z + 0.5) * np.pi / DEPTH
    OMEGA = np.sqrt(N2) * KX / np.sqrt(KX ** 2 + MZ ** 2)
    OMEGA_HYDRO = np.sqrt(N2) * KX / MZ
PERIOD = 2.0 * np.pi / OMEGA
# largest speed of the exact wave (any phase): the amplitude diagnostic's scale
SPEED_AMP = GRAV * AMP * KX / OMEGA if CASE == "surface" else AMP * max(1.0, MZ / KX)
T_END = PERIODS * PERIOD


def exact(xp, zp, t):
    """Exact (u, w, p, b) at nondimensional points (x', z'), time t [s]."""
    th = KX * LENGTH * xp - OMEGA * t
    zz = DEPTH * zp                                 # z + H [m]
    if CASE == "surface":
        ch = np.cosh(KX * DEPTH)
        C, S = np.cosh(KX * zz) / ch, np.sinh(KX * zz) / ch
        u0 = GRAV * AMP * KX / OMEGA
        return u0 * C * np.cos(th), u0 * S * np.sin(th), GRAV * AMP * C * np.cos(th), 0.0 * th
    cz, sz = np.cos(MZ * zz), np.sin(MZ * zz)
    return (-(AMP * MZ / KX) * cz * np.sin(th), AMP * sz * np.cos(th),
            -(AMP * MZ * OMEGA / KX ** 2) * cz * np.sin(th),
            (N2 * AMP / OMEGA) * sz * np.sin(th))


def exact_eta(xp, t):
    """Free-surface elevation [m] (surface case)."""
    return AMP * np.cos(KX * LENGTH * xp - OMEGA * t)


def make_pdo():
    """-delta^2 phi_xx - phi_zz in hpsalt's convention (-c11 dxx - c22 dyy)."""
    return pdo.PDO_2d(c11=pdo.const(c=DELTA * DELTA), c22=pdo.const(c=1.0))


################################################################
#
#   GEOMETRY: unit square (x', z'), x-periodic via cyclic slabs
#
################################################################

BNDS = [[0.0, 0.0], [1.0, 1.0]]
# x faces: the slab interfaces. z' = 0: bottom, Neumann. z' = 1: top, Dirichlet.
BC_TYPES = {"x": "dirichlet", "y_lo": "neumann", "y_hi": "dirichlet"}


def slice_dSlabs(N):
    """N double-wide slabs; slab n is centered on interface x' = n*Hs. Slab 0
    straddles the seam, on [-Hs, +Hs] (every callable is 1-periodic in x')."""
    dSlabs, connectivity = [], []
    Hs = (BNDS[1][0] - BNDS[0][0]) / N
    for n in range(N):
        c = BNDS[0][0] + n * Hs
        dSlabs += [[[c - Hs, BNDS[0][1]], [c + Hs, BNDS[1][1]]]]
        connectivity += [[(n - 1) % N, (n + 1) % N]]
    return dSlabs, connectivity, Hs


def gb(pts):
    """Global Dirichlet boundary = the top. The bottom is Neumann, so its
    points are unknowns of the slab solvers, never boundary points."""
    lib = torch if torch.is_tensor(pts) else np
    return lib.abs(pts[:, 1] - BNDS[1][1]) < 1e-14


################################################################
#
#   KEPT PER-SLAB SOLVERS
#
################################################################

class SlabSolve:
    """Per double slab: interface rhs from a body load + top / bottom data, and
    reconstruction of the full leaf field. Trimmed from
    channel_barotropic_timestep.py's SlabSolve; the differences:
      * one leaf factorization (A_cc LU, S = -A_cc^{-1} A_cx) serves every
        leaf, since the operator has constant coefficients and the leaves are
        congruent
      * top-face bookkeeping (the leaf node of each Dirichlet top point), for
        the free-surface update
    """

    def __init__(self, geom, diff_op, opts, gb_vec, own_split=None):
        self.sv = solverWrap.solverWrapper(opts)
        with redirect_stdout(io.StringIO()):
            self.sv.construct(np.array(geom), diff_op)
        sl = oms.slab(np.array(geom), gb_vec)
        (self.Il, self.Ir, self.Ic,
         self.Igb, self.XXi, self.XXb) = sl.compute_idxs_and_pts(self.sv)
        if torch.is_tensor(self.XXi):
            self.XXi = self.XXi.detach().cpu().numpy()
        if torch.is_tensor(self.XXb):
            self.XXb = self.XXb.detach().cpu().numpy()

        dd = self.sv.solver                       # hpsalt Domain_Driver
        hps = dd.hps
        self.dd = dd
        if hps.interpolate:
            raise RuntimeError("this script assumes Chebyshev leaf faces (no mixed terms)")
        self.gx = hps.grid_xx.detach().cpu().numpy()    # (nboxes, p^2, 2)
        self.nb, self.pp2 = self.gx.shape[0], self.gx.shape[1]
        D1 = hps.H.Ds[3].detach().cpu().numpy()         # leaf d/dx'
        D2 = hps.H.Ds[4].detach().cpu().numpy()         # leaf d/dz'
        self.D1T, self.D2T = np.ascontiguousarray(D1.T), np.ascontiguousarray(D2.T)
        # the property behind the round-off interior divergence (see header)
        D11 = hps.H.Ds[0].detach().cpu().numpy()
        D22 = hps.H.Ds[1].detach().cpu().numpy()
        self.d2_defect = max(np.abs(D1 @ D1 - D11).max() / np.abs(D11).max(),
                             np.abs(D2 @ D2 - D22).max() / np.abs(D22).max())

        self.Aib_lr = self.sv.Aib[:, np.concatenate((self.Il, self.Ir))].tocsr()
        self.Aib_gb = self.sv.Aib[:, self.Igb].tocsr()
        assert np.allclose(np.asarray(self.sv.XXfull), self.gx.reshape(-1, 2)), \
            "grid_xx flattening does not match XXfull ordering"

        # Neumann (bottom) points: leaf node and outward normal z-component
        if not dd.has_neumann:
            raise RuntimeError("the bottom must be a Neumann face of the slab solver")
        self.Jx_np = np.asarray(hps.H.JJ.Jx)
        self.Jc_np = np.asarray(hps.H.JJ.Jc)
        size_ext = len(self.Jx_np)
        single = hps.I_single.detach().cpu().numpy()
        self.neu_box, self.neu_node = single // size_ext, self.Jx_np[single % size_ext]
        self.neu_nz = dd.normals_Ntot[:, 1].detach().cpu().numpy()
        assert np.allclose(self.gx[self.neu_box, self.neu_node],
                           dd.XX_active[dd.I_Ntot].detach().cpu().numpy()), \
            "Neumann points are not the leaf bottom nodes"
        assert np.all(self.neu_nz == -1.0), "Neumann points are not all on the bottom"

        # "own" boxes: the left half [c - Hs, c) of each double slab
        if own_split is not None:
            self.own = np.where(self.gx[:, :, 0].mean(axis=1) < own_split)[0]
        else:
            self.own = np.arange(self.nb)

        # leaf node layout: all leaves are congruent, so one (ix, iz) serves all
        g0 = self.gx[0]
        uxn, uzn = np.unique(np.round(g0[:, 0], 12)), np.unique(np.round(g0[:, 1], 12))
        self.ix = np.searchsorted(uxn, np.round(g0[:, 0], 12))
        self.iz = np.searchsorted(uzn, np.round(g0[:, 1], 12))
        self.nx, self.nz = len(uxn), len(uzn)
        rel = self.gx - self.gx[:, :1, :]
        assert np.allclose(rel, rel[0]), "leaves are not congruent"
        onx = (self.ix == 0) | (self.ix == self.nx - 1)
        onz = (self.iz == 0) | (self.iz == self.nz - 1)
        self.is_corner, self.is_edge = onx & onz, (onx | onz) & ~(onx & onz)
        self.is_int = ~(onx | onz)
        self.is_xedge, self.is_zedge = onx & ~onz, onz & ~onx   # on a leaf x- / z-edge
        assert np.array_equal(np.flatnonzero(self.is_int), np.sort(self.Jc_np)) and \
            np.array_equal(np.flatnonzero(self.is_edge), np.sort(self.Jx_np)), \
            "leaf nodes are not Jc (interior) + Jx (edges) + 4 corners"
        # node index of (ix, iz), and the leaf's z'-integration matrix:
        # (Qz g)_k = int_{z_k}^{z_top} of the Chebyshev interpolant of g
        self.idx2d = np.zeros((self.nx, self.nz), dtype=int)
        self.idx2d[self.ix, self.iz] = np.arange(self.pp2)
        tz = (2.0 * uzn - uzn[0] - uzn[-1]) / (uzn[-1] - uzn[0])
        V = np.polynomial.chebyshev.chebvander(tz, self.nz - 1)
        VI = np.column_stack([np.polynomial.chebyshev.chebval(
            tz, np.polynomial.chebyshev.chebint(np.eye(self.nz)[m])) for m in range(self.nz)])
        A = np.linalg.solve(V.T, VI.T).T * 0.5 * (uzn[-1] - uzn[0])   # antiderivative at the nodes
        self.QzT = np.ascontiguousarray((A[-1] - A).T)
        # outward normal at each face node, in Jx order (no corners in Jx)
        jx_, jz_ = self.ix[self.Jx_np], self.iz[self.Jx_np]
        self.nxJ = (jx_ == self.nx - 1).astype(float) - (jx_ == 0)
        self.nzJ = (jz_ == self.nz - 1).astype(float) - (jz_ == 0)
        # leaf-edge node lists (non-corner), ordered along the edge
        along = lambda sel, key: np.flatnonzero(sel)[np.argsort(key[sel])]
        self.eL = along((self.ix == 0) & ~onz, self.iz)
        self.eR = along((self.ix == self.nx - 1) & ~onz, self.iz)
        self.eB = along((self.iz == 0) & ~onx, self.ix)
        self.eT = along((self.iz == self.nz - 1) & ~onx, self.ix)
        # box grid: box = i * n1 + j, x-index i slowest (hpsalt)
        self.n1 = int(round((BNDS[1][1] - BNDS[0][1]) / (uzn[-1] - uzn[0])))
        self.n0 = self.nb // self.n1

        # corner repair: corners are not dofs; each is filled by barycentric
        # extrapolation along its x-edge from that edge's non-corner nodes
        self.cfix_idx, rows, wts = [], [], []
        for ci, cj in ((0, 0), (0, self.nz - 1), (self.nx - 1, 0), (self.nx - 1, self.nz - 1)):
            row = np.flatnonzero((self.iz == cj) & ~onx)
            xs = g0[row, 0]
            bw = np.array([1.0 / np.prod(xs[j] - np.delete(xs, j)) for j in range(len(xs))])
            w = bw / (uxn[ci] - xs)
            self.cfix_idx.append(int(np.flatnonzero((self.ix == ci) & (self.iz == cj))[0]))
            rows.append(row); wts.append(w / w.sum())
        self.cfix_idx = np.array(self.cfix_idx)
        self.cfix_row, self.cfix_wts = np.array(rows), np.array(wts)   # (4, p)

        # top Dirichlet points (Igb) -> their leaf nodes
        lut = {(round(float(x), 9), round(float(z), 9)): (b, j)
               for b in range(self.nb) for j, (x, z) in enumerate(self.gx[b])
               if self.iz[j] == self.nz - 1 and not self.is_corner[j]}
        # (in the model Igb is exactly the top; the gate's Igb also holds x faces)
        top = self.Igb[np.abs(self.XXb[self.Igb, 1] - BNDS[1][1]) < 1e-12]
        bj = [lut[(round(float(x), 9), round(float(z), 9))] for x, z in self.XXb[top]]
        self.top_box = np.array([b for b, _ in bj], dtype=int)
        self.top_node = np.array([j for _, j in bj], dtype=int)
        self.top_x = self.XXb[top, 0]
        self.top_is_Igb = len(top) == len(self.Igb)

        self._build_leaf_cache()

    def surface_columns(self, eta):
        """eta on the x-nodes of each leaf column, (n0, nx). eta is given on the
        top Dirichlet points (no leaf corners); the two end x-nodes of a column,
        the leaf vertices, are filled by the barycentric extrapolation along x
        that fix_corners uses, per leaf."""
        E = np.zeros((self.n0, self.nx))
        E[self.top_box // self.n1, self.ix[self.top_node]] = eta
        for k in (1, 3):                              # the two top-row corners
            E[:, self.ix[self.cfix_idx[k]]] = E[:, self.ix[self.cfix_row[k]]] @ self.cfix_wts[k]
        return E

    def integrate_down(self, G):
        """Phi (n0, n1, nx, nz) with d Phi/dz' = G and Phi = 0 on top, for a leaf
        field G (nb, p^2): Phi(x', z') = -int_{z'}^{1} G dz', column by column.
        Within a leaf the Chebyshev interpolant of G along z' is integrated
        exactly (Qz); the leaves above add their full-height integrals, so Phi
        is continuous across leaf z-edges by construction."""
        loc = G[:, self.idx2d] @ self.QzT                      # (nb, nx, nz): z_k .. leaf top
        loc = loc.reshape(self.n0, self.n1, self.nx, self.nz)
        full = loc[..., 0]                                     # whole-leaf integrals
        above = np.cumsum(full[:, ::-1], axis=1)[:, ::-1] - full
        return -(loc + above[..., None])

    def from_columns(self, P4):
        """(n0, n1, nx, nz) -> leaf field (nb, p^2)."""
        return P4.reshape(self.nb, self.nx, self.nz)[:, self.ix, self.iz]

    def column_field(self, E):
        """Leaf field (nb, p^2) equal to E (n0, nx) at every depth."""
        return np.repeat(E, self.n1, axis=0)[:, self.ix]

    def gradx(self, F):
        return F @ self.D1T

    def gradz(self, F):
        return F @ self.D2T

    def _build_leaf_cache(self):
        """ONE leaf: LU of A_cc and S = -A_cc^{-1} A_cx (hpsalt's own A_loc),
        plus the index maps of hps.reduce_body / hps.expand_boundary_data."""
        dd, hps = self.dd, self.dd.hps
        Jc, Jx = torch.as_tensor(self.Jc_np), torch.as_tensor(self.Jx_np)
        Aloc = leaf_ops.get_Aloc_2d(hps.p, hps.grid_xx, hps.H.Ds, hps.pdo, 0, 1, CPU)[0]
        self.lu, self.piv = torch.linalg.lu_factor(Aloc[Jc[:, None], Jc])
        self.S = -torch.linalg.lu_solve(self.lu, self.piv, Aloc[Jc[:, None], Jx])
        self.Nxc = torch.as_tensor(np.asarray(hps.H.Nx))[:, Jc]

        I_unique = hps.I_unique.detach().cpu().numpy()
        c1, c2 = hps.I_copy1.detach().cpu().numpy(), hps.I_copy2.detach().cpu().numpy()
        self.Ji_np = dd.Ji.detach().cpu().numpy()
        self.IX_np = dd.I_Xtot.detach().cpu().numpy()
        self.nC = len(dd.I_Ctot)                  # Neumann rows of Aii follow these
        self.n_unique = len(I_unique)
        self.red_c1, self.red_c2 = c1, c2
        self.red_idx = I_unique[self.Ji_np]
        src = np.full(self.nb * len(self.Jx_np), -1)
        src[I_unique] = np.arange(self.n_unique)
        src[c2] = src[c1]
        assert (src >= 0).all(), "a leaf face slot has no unique point"
        self.exp_src = src.reshape(self.nb, len(self.Jx_np))

    def fix_corners(self, uu):
        uu[:, self.cfix_idx] = np.einsum('kj,bkj->bk', self.cfix_wts, uu[:, self.cfix_row])
        return uu

    def normal_flux(self, U, Wf):
        """Outward normal component of (U / delta, Wf) at every leaf's face
        nodes, (nb, faces): the edge data of body_load."""
        return self.nxJ * U[:, self.Jx_np] / DELTA + self.nzJ * Wf[:, self.Jx_np]

    def body_load(self, F, fgb, gN=None, q=None):
        """w_c = A_cc^{-1} f_c on every leaf (one multi-rhs solve), and the
        skeleton rhs with zero interface data, b0 = b_C + edge data
        - Aib[:, Igb] fgb. Returns the `load` (b0, w_c).

        Edge data, one of:
          gN  the outward d phi/dn on the Neumann (bottom) points
          q   (nb, faces) per-leaf outward-normal data on every leaf face node
              (normal_flux). A skeleton row is the SUM of the outward d phi/dn
              of the leaves sharing the node, so its data is the sum of their q:
              on the bottom that is gN, and on an internal leaf edge it is the
              jump of the normal predictor velocity -- zero if the predictor is
              continuous, and otherwise exactly what makes the PROJECTED normal
              velocity continuous there."""
        fc = torch.from_numpy(np.ascontiguousarray(F[:, self.Jc_np].T))     # (n_c, nb)
        wc = torch.linalg.lu_solve(self.lu, self.piv, fc)                   # (n_c, nb)
        h = (-(self.Nxc @ wc)).T.reshape(-1).numpy().copy()                 # (nb * faces,)
        if q is not None:
            h += q.reshape(-1)
        h[self.red_c1] += h[self.red_c2]
        b0 = h[self.red_idx]
        if gN is not None:
            b0[self.nC:] += np.asarray(gN).ravel()
        if len(self.Igb):
            b0 = b0 - self.Aib_gb @ fgb
        return b0, wc

    def body_rhs(self, F, fgb, q):
        load = self.body_load(F, fgb, q=q)
        return np.asarray(self.sv.solver_ii @ load[0]).ravel()[self.Ic], load

    def local_solve(self, F, fgb, gN):
        return np.asarray(self.sv.solver_ii @ self.body_load(F, fgb, gN)[0]).ravel()

    def reconstruct(self, ul, ur, fgb, load):
        b0, wc = load
        ulr = np.concatenate((ul, ur))
        b = b0 - self.Aib_lr @ ulr if ulr.size else b0
        sol = np.zeros(self.n_unique)
        sol[self.Ji_np] = np.asarray(self.sv.solver_ii @ b).ravel()
        g = np.zeros(self.XXb.shape[0])
        g[self.Il], g[self.Ir], g[self.Igb] = ul, ur, fgb
        sol[self.IX_np] = g
        ux = torch.from_numpy(sol[self.exp_src].T.copy())                   # (faces, nb)
        uu = np.zeros((self.nb, self.pp2))
        uu[:, self.Jx_np] = ux.T.numpy()
        uu[:, self.Jc_np] = (wc + self.S @ ux).T.numpy()
        return self.fix_corners(uu)

    def reconstruct_ref(self, ul, ur, fgb, F, gN):
        """reconstruct through hpsalt's solve_dir_full (reference path)."""
        g = np.zeros(self.XXb.shape[0])
        g[self.Il], g[self.Ir], g[self.Igb] = ul, ur, fgb
        with redirect_stdout(io.StringIO()):
            uu = self.sv.solver.solve_dir_full(
                torch.from_numpy(g[:, None]), ff_body=torch.from_numpy(F.reshape(-1, 1).copy()),
                uu_neu=gN)
        uu = uu.detach().cpu().numpy() if torch.is_tensor(uu) else np.asarray(uu)
        return self.fix_corners(uu.real.reshape(self.nb, self.pp2))

    def edge_jumps(self, U, Wf):
        """Max jump of the NORMAL velocity across this slab's internal leaf
        edges, non-corner nodes: u across x-edges, w across z-edges."""
        U4 = U.reshape(self.n0, self.n1, self.pp2)
        W4 = Wf.reshape(self.n0, self.n1, self.pp2)
        jx = np.abs(U4[:-1][:, :, self.eR] - U4[1:][:, :, self.eL]).max()
        jz = np.abs(W4[:, :-1][:, :, self.eT] - W4[:, 1:][:, :, self.eB]).max() \
            if self.n1 > 1 else 0.0
        return jx, jz


################################################################
#
#   GATE: manufactured cubic on ONE double slab
#
################################################################

def gate(geom, opts):
    gb_all = lambda q: np.ones(q.shape[0], dtype=bool) if not torch.is_tensor(q) \
        else torch.ones(q.shape[0], dtype=torch.bool)
    ss = SlabSolve(geom, make_pdo(), opts, gb_all)
    u_ex = lambda P: P[..., 0] ** 3 + P[..., 1] ** 3
    xg, zg = ss.gx[:, :, 0], ss.gx[:, :, 1]
    Ue = u_ex(ss.gx)
    F = -DELTA * DELTA * 6.0 * xg - 6.0 * zg

    err_dx = np.max(np.abs(ss.gradx(Ue) - 3.0 * xg ** 2)) / np.max(3.0 * xg ** 2)
    err_dz = np.max(np.abs(ss.gradz(Ue) - 3.0 * zg ** 2)) / np.max(3.0 * zg ** 2)

    fgb = u_ex(ss.XXb[ss.Igb, :])
    zN = ss.gx[ss.neu_box, ss.neu_node][:, 1]
    gN = (ss.neu_nz * 3.0 * zN ** 2)[:, None]       # = 0 on z' = 0: add a linear term
    # a cubic has zero normal derivative on z' = 0, which would not test the
    # Neumann data; u_ex + z' does (A z' = 0, so F is unchanged)
    u_ex2 = lambda P: u_ex(P) + P[..., 1]
    Ue = u_ex2(ss.gx)
    fgb = u_ex2(ss.XXb[ss.Igb, :])
    gN = gN + ss.neu_nz[:, None]

    ui = ss.local_solve(F, fgb, gN)
    ue_i = u_ex2(ss.XXi)
    err_skel = np.linalg.norm(ui - ue_i) / np.linalg.norm(ue_i)

    load = ss.body_load(F, fgb, gN)
    uu = ss.reconstruct(np.zeros(0), np.zeros(0), fgb, load)
    err_rec = np.linalg.norm(uu - Ue) / np.linalg.norm(Ue)
    uu_ref = ss.reconstruct_ref(np.zeros(0), np.zeros(0), fgb, F, gN)
    err_ref = np.linalg.norm(uu - uu_ref) / np.linalg.norm(uu_ref)

    dudn = ss.neu_nz * ss.gradz(uu)[ss.neu_box, ss.neu_node]
    err_flux = np.linalg.norm(dudn - gN[:, 0]) / np.linalg.norm(gN)

    print("=============GATE (manufactured cubic, one slab)=============")
    print("leaf d/dx' matrix rel. err   = ", '%10.3E' % err_dx)
    print("leaf d/dz' matrix rel. err   = ", '%10.3E' % err_dz)
    print("D1 D1 = D11, D2 D2 = D22     = ", '%10.3E' % ss.d2_defect)
    print("skeleton body-rhs rel. err   = ", '%10.3E' % err_skel)
    print("reconstruction rel. err      = ", '%10.3E' % err_rec)
    print("one-leaf cache vs hpsalt     = ", '%10.3E' % err_ref)
    print("bottom du/dn vs data         = ", '%10.3E' % err_flux)
    print("=============================================================")
    worst = max(err_dx, err_dz, ss.d2_defect, err_skel, err_rec, err_ref, err_flux)
    if worst > GATE_TOL:
        raise RuntimeError("GATE FAILED: worst rel. err %.3E > %.1E" % (worst, GATE_TOL))


################################################################
#
#   THE MODEL
#
################################################################

class SliceModel:
    """Projection model on the slice. __init__ assembles the S-maps and
    factors the cyclic interface system ONCE; the operator is independent of
    dt, so start(dt) / step() can be rerun for any dt on the same factors.
    State u, w, b live on the per-slab leaf grids (nboxes, p^2), each
    overlapping slab carrying its own copy; eta lives on each slab's top
    Dirichlet points."""

    def __init__(self, assembler, dSlabs, connectivity, Hs, opts):
        self.diff_op = make_pdo()
        self.connectivity = connectivity
        self.N = len(dSlabs)
        zero_bc = lambda q: np.zeros(q.shape[0])

        tic = time.perf_counter()
        self.OMS = oms.oms(dSlabs, self.diff_op, gb, opts, connectivity, offload=False)
        with redirect_stdout(io.StringIO()):
            rhs0, self.Ntot = self.OMS.construct_Stot_helper(zero_bc, assembler, dbg=0)
        S_list, self.nc = self.OMS.hbs_blocks, self.OMS.nc
        self.t_asm = time.perf_counter() - tic
        assert all(list(d) == list(range(i * self.nc, (i + 1) * self.nc))
                   for i, d in enumerate(self.OMS.glob_target_dofs)), \
            "interface dofs are not contiguous per slab"

        I_nc = np.eye(self.nc)
        dense = lambda blk: blk if isinstance(blk, np.ndarray) else np.asarray(blk @ I_nc)
        # coupling strength / compressibility of one S block (see S-MAP DECAY)
        sv = np.linalg.svd(dense(S_list[self.N // 2][0]), compute_uv=False)
        self.S_norm = sv[0]
        self.S_rank = {tol: int((sv > tol).sum()) for tol in (1e-6, 1e-10, 1e-14)}

        tic = time.perf_counter()
        if SOLVER == "rb":
            S_rb = [[dense(blk) for blk in blocks] for blocks in S_list]
            self.rb = RedBlackSolver(self.nc, cyclic=True)
            self.rb.factorize(S_rb, [I_nc] * self.N)
        elif SOLVER == "rbhbs":
            tree0 = S_list[0][0].tree
            if not all(np.array_equal(blk.tree.perm_leaf, tree0.perm_leaf)
                       and blk.tree.nleaves == tree0.nleaves
                       for blocks in S_list for blk in blocks):
                raise RuntimeError("HBS cluster trees differ between interfaces")
            self.rbhbs = omsdirectsolveHBS.RedBlackSolverHBS(
                self.nc, RB_RK, tree0, S_list[0][0].quad, cyclic=True, seed=RNG_SEED)
            with redirect_stdout(io.StringIO()):
                self.rbhbs.factorize(S_list)
        else:
            self.T, self.smw = omsdirectsolve.build_block_cyclic_tridiagonal_solver(
                self.OMS, S_list, rhs0, self.Ntot, self.nc)
        self.t_fac = time.perf_counter() - tic

        # solver check on one random rhs, against a second dense factorization
        r = np.random.default_rng(0).standard_normal(self.Ntot)
        if SOLVER == "rb":
            T_, smw_ = omsdirectsolve.build_block_cyclic_tridiagonal_solver(
                self.OMS, S_list, rhs0, self.Ntot, self.nc)
            x_ref = omsdirectsolve.block_cyclic_tridiagonal_solve(self.OMS, T_, smw_, r)
            self.solver_check_label = "red-black vs Thomas"
        else:
            ref_ = RedBlackSolver(self.nc, cyclic=True)
            ref_.factorize([[dense(blk) for blk in blocks] for blocks in S_list], [I_nc] * self.N)
            with redirect_stdout(io.StringIO()):
                x_ref = np.asarray(ref_.solve(r)).ravel()
            self.solver_check_label = ("HBS red-black (rank %d) vs dense red-black" % RB_RK
                                       if SOLVER == "rbhbs" else "Thomas + SMW vs red-black")
        self.solver_check = np.linalg.norm(self.solve(r) - x_ref) / np.linalg.norm(x_ref)

        tic = time.perf_counter()
        self.sl = [SlabSolve(dSlabs[n], self.diff_op, opts, gb, own_split=n * Hs)
                   for n in range(self.N)]
        self.t_keep = time.perf_counter() - tic
        # slab i's right half and slab i+1's left half are the same boxes
        s0, s1 = self.sl[0], self.sl[1 % self.N]
        self.half = s0.nb // 2
        assert all(s.top_is_Igb for s in self.sl), "Dirichlet boundary is not just the top"
        # global index of the leaf vertex on the left of each leaf column (x' mod 1)
        wl = 2.0 * Hs / s0.n0
        self.nvtx = int(round(1.0 / wl))
        self.vtx_left = []
        for s in self.sl:
            xl = s.gx[::s.n1, np.flatnonzero(s.ix == 0)[0], 0]
            vl = np.rint(xl / wl).astype(int)
            assert np.allclose(vl * wl, xl), "leaf x-edges are not on the global vertex grid"
            self.vtx_left.append(vl % self.nvtx)
        assert np.allclose(s0.gx[self.half:], s1.gx[:self.half]), \
            "overlap boxes of neighboring slabs do not line up"

    def surface_fields(self, etas):
        """Per slab, the leaf field that is eta(x') at every depth, with ONE
        value per leaf vertex: the mean of the extrapolations of every leaf
        holding it (two leaves in each of the two overlapping slabs). A
        double-valued vertex would make phi_s, and so the pressure, jump across
        leaf x-edges; phi_nh, continuous by construction, cannot undo that."""
        Es = [s.surface_columns(e) for s, e in zip(self.sl, etas)]
        tot, cnt = np.zeros(self.nvtx), np.zeros(self.nvtx)
        for E, vl in zip(Es, self.vtx_left):
            np.add.at(tot, vl, E[:, 0]); np.add.at(cnt, vl, 1.0)
            vr = (vl + 1) % self.nvtx
            np.add.at(tot, vr, E[:, -1]); np.add.at(cnt, vr, 1.0)
        mean = tot / cnt
        out = []
        for s, E, vl in zip(self.sl, Es, self.vtx_left):
            E[:, 0], E[:, -1] = mean[vl], mean[(vl + 1) % self.nvtx]
            out.append(s.column_field(E))
        return out

    def hydrostatic_fields(self, Gs):
        """Per slab, the leaf field Phi with d Phi/dz' = G, Phi = 0 on top
        (SlabSolve.integrate_down), with ONE value per node on the leaf x-edges:
        the mean over every leaf holding the edge (two leaves in each of the two
        overlapping slabs). The copies of G on a shared x-edge differ slightly
        -- there G follows the tangential velocity, which is not continuous to
        round-off -- and a double-valued Phi would make the pressure jump."""
        Ps = [s.integrate_down(G) for s, G in zip(self.sl, Gs)]
        s0 = self.sl[0]
        tot, cnt = np.zeros((self.nvtx, s0.n1, s0.nz)), np.zeros(self.nvtx)
        for P4, vl in zip(Ps, self.vtx_left):
            vr = (vl + 1) % self.nvtx
            np.add.at(tot, vl, P4[:, :, 0, :]); np.add.at(cnt, vl, 1.0)
            np.add.at(tot, vr, P4[:, :, -1, :]); np.add.at(cnt, vr, 1.0)
        mean = tot / cnt[:, None, None]
        out = []
        for s, P4, vl in zip(self.sl, Ps, self.vtx_left):
            P4[:, :, 0, :], P4[:, :, -1, :] = mean[vl], mean[(vl + 1) % self.nvtx]
            out.append(s.from_columns(P4))
        return out

    def solve(self, rhs):
        """Interface system (I + S) u = rhs with the stored factorization."""
        if SOLVER == "rb":
            with redirect_stdout(io.StringIO()):
                return np.asarray(self.rb.solve(rhs)).ravel()
        if SOLVER == "rbhbs":
            with redirect_stdout(io.StringIO()):
                x = self.rbhbs.solve(rhs)
            return (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)).ravel()
        return omsdirectsolve.block_cyclic_tridiagonal_solve(self.OMS, self.T, self.smw, rhs)

    def start(self, dt):
        """Exact initial state: u, w at t = 0; b, eta at dt/2 if staggered."""
        self.dt, self.t = dt, 0.0
        th = 0.5 * dt if STAGGER else 0.0
        self.u, self.w, self.b, self.eta, self.pr = [], [], [], [], []
        for s in self.sl:
            xg, zg = s.gx[:, :, 0], s.gx[:, :, 1]
            u, w, _, _ = exact(xg, zg, 0.0)
            self.u.append(u); self.w.append(w)
            self.b.append(exact(xg, zg, th)[3])
            self.eta.append(exact_eta(s.top_x, th) if FREE_SURFACE else np.zeros(len(s.Igb)))
            self.pr.append(np.zeros_like(u))

    def step(self):
        dt = self.dt
        tic = time.perf_counter()
        rhstot = np.zeros(self.Ntot)
        fgbs, loads, ustars, wstars, phiss = [], [], [], [], []
        nh = [0.0, 0.0]                              # max |phi_nh|, max |phi_s|
        div_pre = 0.0
        eta_cols = self.surface_fields(self.eta) if SPLIT and FREE_SURFACE else None
        phi_h = self.hydrostatic_fields([dt * b_ for b_ in self.b]) if SPLIT and N2 > 0.0 else None
        for i, s in enumerate(self.sl):
            us, ws = self.u[i], self.w[i] + dt * self.b[i]
            if SPLIT:
                # hydrostatic pressure taken out: phi = phi_s + phi_h + phi_nh,
                # phi_s = (dt/H) g eta at every depth, d(phi_h)/dz' = dt b with
                # phi_h = 0 on top. Their gradients go into the predictor (the
                # z-gradient of phi_h cancels dt b up to the truncation error
                # of the integration), and phi_nh has zero data on top.
                phis = 0.0
                if eta_cols is not None:
                    phis = (dt / DEPTH) * GRAV * eta_cols[i]
                if phi_h is not None:
                    phis = phis + phi_h[i]
                if eta_cols is not None or phi_h is not None:
                    # leaf corners as fix_corners fills them for phi_nh, so the
                    # corner values of the full pressure are those of the
                    # unsplit form. (Left as integrated, the corners of phi_h
                    # carry the corner values of b, which nothing constrains:
                    # the divergence on leaf z-edges was then ~100x larger.)
                    phis = s.fix_corners(phis.copy())
                    us = us - DELTA * s.gradx(phis)
                    if phi_h is not None:
                        ws = ws - s.gradz(phis)
                fgb = np.zeros(len(s.Igb))
            else:
                phis = 0.0
                fgb = (dt / DEPTH) * GRAV * self.eta[i]
            phiss.append(phis)
            dv = DELTA * s.gradx(us) + s.gradz(ws)
            div_pre = max(div_pre, np.abs(dv).max())
            # edge data: bottom rows get n_z w* (no flow through the bottom),
            # internal leaf edges the jump of the normal predictor velocity
            rhstot[i * self.nc:(i + 1) * self.nc], load = \
                s.body_rhs(-dv, fgb, s.normal_flux(us, ws))
            fgbs.append(fgb); loads.append(load); ustars.append(us); wstars.append(ws)
        t_rhs = time.perf_counter() - tic

        tic = time.perf_counter()
        uhat = self.solve(rhstot)
        t_slv = time.perf_counter() - tic

        tic = time.perf_counter()
        for i, s in enumerate(self.sl):
            kl, kr = self.connectivity[i]
            phi = s.reconstruct(uhat[kl * self.nc:(kl + 1) * self.nc],
                                uhat[kr * self.nc:(kr + 1) * self.nc], fgbs[i], loads[i])
            self.u[i] = ustars[i] - DELTA * s.gradx(phi)
            self.w[i] = wstars[i] - s.gradz(phi)
            self.b[i] = self.b[i] - dt * N2 * self.w[i]
            if FREE_SURFACE:
                self.eta[i] = self.eta[i] + dt * self.w[i][s.top_box, s.top_node]
            nh = [max(nh[0], np.abs(phi).max()), max(nh[1], np.abs(phiss[i]).max())]
            self.pr[i] = (phi + phiss[i]) * (DEPTH / dt)    # pressure of this step
        t_rec = time.perf_counter() - tic
        self.t += dt
        d = self.diagnostics()
        d.update(div_pre=div_pre, t_rhs=t_rhs, t_slv=t_slv, t_rec=t_rec,
                 nh_frac=nh[0] / nh[1] if nh[1] > 0 else np.nan)
        return d

    def diagnostics(self):
        """Errors against the exact solution (own boxes, max norm relative to
        the exact field's max) and divergence / continuity measures. div is
        delta u_x' + w_z' = H * (physical divergence)."""
        t, dt = self.t, self.dt
        th = t + 0.5 * dt if STAGGER else t          # time level of b, eta
        tp = t - 0.5 * dt if STAGGER else t          # time level of the pressure
        e = dict(u=0.0, w=0.0, p=0.0, b=0.0, eta=0.0)
        m = dict(u=0.0, w=0.0, p=0.0, b=0.0, eta=0.0)
        div = dict(int=0.0, xedge=0.0, zedge=0.0, corner=0.0)
        scale = wbot = jx = jz = mis = 0.0
        for i, s in enumerate(self.sl):
            o = s.own
            xg, zg = s.gx[o, :, 0], s.gx[o, :, 1]
            ue, we, _, _ = exact(xg, zg, t)
            pe, be = exact(xg, zg, tp)[2], exact(xg, zg, th)[3]
            for k, num, ex in (("u", self.u[i][o], ue), ("w", self.w[i][o], we),
                               ("p", self.pr[i][o], pe), ("b", self.b[i][o], be)):
                e[k] = max(e[k], np.abs(num - ex).max()); m[k] = max(m[k], np.abs(ex).max())
            if FREE_SURFACE:
                ee = exact_eta(s.top_x, th)
                e["eta"] = max(e["eta"], np.abs(self.eta[i] - ee).max())
                m["eta"] = max(m["eta"], np.abs(ee).max())
            ux, wz = DELTA * s.gradx(self.u[i]), s.gradz(self.w[i])
            dv = np.abs(ux + wz)
            scale = max(scale, np.abs(ux).max(), np.abs(wz).max())
            div["int"] = max(div["int"], dv[:, s.is_int].max())
            div["xedge"] = max(div["xedge"], dv[:, s.is_xedge].max())
            div["zedge"] = max(div["zedge"], dv[:, s.is_zedge].max())
            div["corner"] = max(div["corner"], dv[:, s.is_corner].max())
            wbot = max(wbot, np.abs(self.w[i][s.neu_box, s.neu_node]).max())
            a, c = s.edge_jumps(self.u[i], self.w[i])
            jx, jz = max(jx, a), max(jz, c)
            j = (i + 1) % self.N
            mis = max(mis, np.abs(self.u[i][self.half:] - self.u[j][:self.half]).max(),
                      np.abs(self.w[i][self.half:] - self.w[j][:self.half]).max())
        umax = max(m["u"], m["w"])
        out = {"err_" + k: (e[k] / m[k] if m[k] > 0 else 0.0) for k in e}
        out.update({"div_" + k: v / scale for k, v in div.items()})
        out.update(w_bot=wbot / umax, jump_x=jx / umax, jump_z=jz / umax, copy_mis=mis / umax)
        # amplitude over ALL nodes (corners included), relative to the exact
        # wave's speed amplitude: bounded for a stable run, whatever the phase error
        out.update(amp=max(max(np.abs(a_).max() for a_ in self.u),
                           max(np.abs(a_).max() for a_ in self.w)) / SPEED_AMP)
        return out

    def run(self, dt, nsteps, keep=False):
        self.start(dt)
        hist = []
        for _ in range(nsteps):
            hist.append(self.step())
            if not np.isfinite(hist[-1]["err_u"]) or hist[-1]["err_u"] > 1e6:
                raise RuntimeError("run blew up at step %d (dt = %g s): the explicit free "
                                   "surface / buoyancy needs a smaller dt" % (len(hist), dt))
        return hist if keep else hist[-1]


################################################################
#
#   DISCRETIZATION + RUN
#
################################################################

p_disc    = p + 2
leaf_size = 2 * p
dSlabs, connectivity, Hs = slice_dSlabs(N)
a = np.array([Hs / npan_x, 0.5 / npan_z])
opts = solverWrap.solverOptions("hpsalt", [p_disc, p_disc], a, bc_types=BC_TYPES)
dt = T_END / NSTEPS

SOLVER_TOKEN = {"rb": "rb", "rbhbs": "rbhbs_rbrk%d" % RB_RK, "thomas": "thomas"}[SOLVER]
graph_directory = "run_sslablu_slice_%s_p%d_N%d_pan%dx%d_delta%g%s_%s_nsteps%d%s" % (
    CASE, p, N, npan_x, npan_z, DELTA, ("_rk%d" % RK) if RK > 0 else "", SOLVER_TOKEN,
    NSTEPS, ("" if STAGGER else "_nostagger") + ("" if SPLIT else "_nosplit"))
os.makedirs(graph_directory, exist_ok=True)


def outpath(name):
    return os.path.join(graph_directory, name)


def make_assembler():
    if RK > 0:
        return mA.rkHMatAssembler(leaf_size, RK, hbs_backend='HBStorch')
    return mA.denseMatAssembler()


S_PRED = 1.0 / (2.0 * np.cosh(np.pi / (2.0 * N * DELTA)))

print("=============SLICE NONHYDROSTATIC SETUP=============")
print("case                     = ", CASE)
print("N slabs / interfaces     = ", N)
print("p_disc                   = ", p_disc)
print("panels (x per slab, z)   = ", npan_x, ",", npan_z)
print("L, H, delta = H/L        = ", '%g m, %g m, %g' % (LENGTH, DEPTH, DELTA))
print("wave: k H                = ", '%.4f' % (KX * DEPTH))
print("      omega (exact)      = ", '%.6E 1/s   period %.4f s' % (OMEGA, PERIOD))
print("      omega (hydrostatic)= ", '%.6E 1/s   (ratio %.4f)' % (OMEGA_HYDRO, OMEGA_HYDRO / OMEGA))
print("top boundary             = ", "free surface, explicit (p = g eta)" if FREE_SURFACE
      else "pressure release (p = 0)")
print("hydrostatic pressure     = ", ("split off: p = %s + p_nh, p_nh = 0 on top  (SSLABLU_SPLIT)"
                                     % ("g eta" if FREE_SURFACE else "p_h(b)"))
      if SPLIT else "not split: one solve for the full pressure")
print("dt / steps / total time  = ", '%.5f s / %d / %.3f s' % (dt, NSTEPS, T_END))
print("time levels              = ", "staggered: b, eta, p at half steps (second order)"
      if STAGGER else "collocated (first order)")
print("S-map assembler          = ", ("HBS rk = %d  (SSLABLU_RK)" % RK) if RK > 0 else "dense")
print("interface solver         = ", {
      "rb": "cyclic red-black (dense)",
      "rbhbs": "cyclic red-black, HBS rk = %d  (SSLABLU_RB_RK)" % RB_RK,
      "thomas": "cyclic block-Thomas (dense) + low-rank SMW"}[SOLVER])
print("output directory         = ", graph_directory)
print("=====================================================")

gate(dSlabs[N // 2], opts)

tic = time.perf_counter()
mod = SliceModel(make_assembler(), dSlabs, connectivity, Hs, opts)
print("assemble / factor / keep-slabs = %.2f / %.2f / %.2f s" % (mod.t_asm, mod.t_fac, mod.t_keep))
print("%s, one random-rhs solve: rel. diff = %.3E" % (mod.solver_check_label, mod.solver_check))
print("S block (nc = %d): |S|_2 = %.3E, predicted 1/(2 cosh(pi/(2 N delta))) = %.3E"
      % (mod.nc, mod.S_norm, S_PRED))
print("S block numerical rank: %s" % ", ".join("%d at %.0E" % (r, tol)
                                                for tol, r in mod.S_rank.items()))

tic = time.perf_counter()
hist = mod.run(dt, NSTEPS, keep=True)
t_run = time.perf_counter() - tic
final = hist[-1]
cols = ["err_u", "err_w", "err_p", "err_b", "err_eta", "div_pre", "div_int", "div_xedge", "div_zedge",
        "div_corner", "w_bot", "jump_x", "jump_z", "copy_mis", "amp", "nh_frac", "t_rhs", "t_slv", "t_rec"]
tt = dt * np.arange(1, NSTEPS + 1)
diag = np.column_stack([tt] + [[h[c] for h in hist] for c in cols])
np.savetxt(outpath("slice_timestep_diag.csv"), diag, delimiter=",",
           header="t," + ",".join(cols), comments="")
worst = {c: max(h[c] for h in hist) for c in cols}

# fields of the main run, before the convergence study overwrites the state
fields = []
for s, u_, w_, p_ in zip(mod.sl, mod.u, mod.w, mod.pr):
    o = s.own
    xg, zg = s.gx[o, :, 0], s.gx[o, :, 1]
    ue, we, _, _ = exact(xg, zg, mod.t)
    pe = exact(xg, zg, mod.t - 0.5 * dt if STAGGER else mod.t)[2]
    fields.append((xg.ravel() % 1.0, zg.ravel(), u_[o].ravel(), w_[o].ravel(), p_[o].ravel(),
                   (u_[o] - ue).ravel(), (w_[o] - we).ravel(), (p_[o] - pe).ravel()))
fields = [np.concatenate(c) for c in zip(*fields)]

# ---- dt convergence: same factors, dt halved --------------------------------
conv = []
if DTCONV > 0:
    for lev in range(DTCONV):
        ns = NSTEPS * 2 ** lev
        d = final if lev == 0 else mod.run(T_END / ns, ns)
        conv.append([T_END / ns] + [d[c] for c in ("err_u", "err_w", "err_p", "err_b", "err_eta")])
    conv = np.array(conv)
    np.savetxt(outpath("slice_timestep_dtconv.csv"), conv, delimiter=",",
               header="dt,err_u,err_w,err_p,err_b,err_eta", comments="")

print("=============SUMMARY==============")
print("case / solver            = ", CASE, "/", SOLVER_TOKEN)
print("p_disc, N, panels        = ", p_disc, ",", N, ",", "%dx%d" % (npan_x, npan_z))
print("delta = H/L              = ", DELTA)
print("interface dofs (N x nc)  = ", "%d x %d" % (N, mod.nc))
print("steps, dt                = ", NSTEPS, ",", '%.5f s' % dt)
print("final rel. err u / w / p = ", '%.3E / %.3E / %.3E' % (final["err_u"], final["err_w"], final["err_p"]))
print("final rel. err %-10s= " % ("eta" if FREE_SURFACE else "b"),
      '%.3E' % (final["err_eta"] if FREE_SURFACE else final["err_b"]))
print("divergence, worst step, relative to max(|delta u_x'|, |w_z'|):")
print("  before projection      = ", '%.3E' % (worst["div_pre"]), " (absolute, 1/s x H)")
print("  leaf-interior nodes    = ", '%.3E' % worst["div_int"])
print("  leaf x-edge nodes      = ", '%.3E' % worst["div_xedge"], " (edges of constant x)")
print("  leaf z-edge nodes      = ", '%.3E' % worst["div_zedge"], " (edges of constant z)")
print("  leaf-corner nodes      = ", '%.3E' % worst["div_corner"])
print("bottom |w| / max speed   = ", '%.3E' % worst["w_bot"])
if SPLIT:
    print("max |p_nh| / max |p_hyd| = ", '%.3E' % worst["nh_frac"])
print("normal-velocity jump across leaf edges (x / z) = ",
      '%.3E / %.3E' % (worst["jump_x"], worst["jump_z"]))
print("overlapping-slab copy mismatch = ", '%.3E' % worst["copy_mis"])
print("max speed / exact wave amplitude: worst step / last step = ",
      '%.6f / %.6f' % (worst["amp"], final["amp"]))
print("per-step rhs / solve / reconstruct (median) = ",
      '%.2E / %.2E / %.2E s' % tuple(np.median([h[c] for h in hist]) for c in ("t_rhs", "t_slv", "t_rec")))
print("run wall time            = ", '%.2f s' % t_run)
if len(conv) > 1:
    print("dt convergence (final-time rel. errors; order = log2 of successive ratios):")
    names = ["u", "w", "p", "eta" if FREE_SURFACE else "b"]
    idx = [1, 2, 3, 5 if FREE_SURFACE else 4]
    print("  %10s " % "dt" + " ".join("%10s %5s" % (n, "ord") for n in names))
    for r in range(len(conv)):
        row = "  %10.5f " % conv[r, 0]
        for j in idx:
            order = np.log2(conv[r - 1, j] / conv[r, j]) if r > 0 and conv[r, j] > 0 else np.nan
            row += "%10.3E %5.2f " % (conv[r, j], order)
        print(row)
print("==================================")

# ---- figures ------------------------------------------------------------------
fx, fz = fields[0] * LENGTH, (fields[1] - 1.0) * DEPTH
fig, axs = plt.subplots(2, 3, figsize=(15, 6), constrained_layout=True)
titles = ["u [m/s]", "w [m/s]", "pressure p [m$^2$/s$^2$]",
          "u error [m/s]", "w error [m/s]", "pressure error [m$^2$/s$^2$]"]
for ax, f, title in zip(axs.ravel(), fields[2:], titles):
    v = np.abs(f).max() or 1.0
    c = ax.tricontourf(fx, fz, f, levels=np.linspace(-v, v, 41), cmap="RdBu_r")
    fig.colorbar(c, ax=ax)
    ax.set_title(title); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
fig.suptitle("%s wave after %g wave period(s), t = %.2f s"
             % ("Surface gravity" if FREE_SURFACE else "Internal", PERIODS, T_END))
fig.savefig(outpath("slice_timestep_fields.png"), dpi=150)
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
ci = {c: 1 + k for k, c in enumerate(cols)}
for c, lab in (("err_u", "u"), ("err_w", "w"), ("err_p", "pressure"),
               ("err_eta", "surface elevation") if FREE_SURFACE else ("err_b", "buoyancy")):
    axs[0].semilogy(tt, diag[:, ci[c]], label=lab)
axs[0].set_title("Relative error against the exact solution")
for c, lab in (("div_int", "leaf-interior nodes"), ("div_xedge", "leaf x-edge nodes"),
               ("div_zedge", "leaf z-edge nodes"),
               ("div_corner", "leaf-corner nodes"), ("jump_x", "normal-velocity jump, x-edges"),
               ("jump_z", "normal-velocity jump, z-edges"), ("w_bot", "bottom w")):
    axs[1].semilogy(tt, np.maximum(diag[:, ci[c]], 1e-17), label=lab)
axs[1].set_title("Divergence and continuity after projection (relative)")
for c, lab in (("t_rhs", "right-hand side"), ("t_slv", "interface solve"), ("t_rec", "reconstruction")):
    axs[2].semilogy(tt, diag[:, ci[c]], label=lab)
axs[2].set_title("Wall time per step [s]")
for ax in axs:
    ax.set_xlabel("time [s]"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.savefig(outpath("slice_timestep_diagnostics.png"), dpi=150)
plt.close(fig)
print("wrote", graph_directory)
