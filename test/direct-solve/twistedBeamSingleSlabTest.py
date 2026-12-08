"""
HBS compression of the slab maps of ONE double slab: twisted beam vs cuboid.

For each geometry, the overlapping slab decomposition (Ns single slabs, Ns - 1
double slabs) is set up as in twistedBeamTest.py, but only the reference
(interior) double slab is discretized, through oms.py's own construction
(stiff_mat_const reference slab: oms._reference_faces).  Its two slab maps

    K_l : left face  (x = c - H) -> central interface (x = c)
    K_r : right face (x = c + H) -> central interface (x = c)

(oms._stmap: v -> (A_ii^{-1} A_ib[:, J] v)[Ic], applied with the local MUMPS
factorization) are compressed with matAssembler.rkHMatAssembler, exactly as
oms does, for every rank given.

Geometries (--geometry, default both, run side by side):
  twisted : the twisted beam [0,L] x [0,1] x [0,1], Helmholtz transformed to
            the reference box (mixed terms -> Gauss-Legendre faces)
  cuboid  : the untransformed cuboid [0,L] x [0,1] x [0,1] (geom_3D/cuboid.py),
            plain Helmholtz; c12 = 0 is passed so that HPS uses the same
            Gauss-Legendre faces, hence the same nodes in the same order
Same Ns, p, HPS leaves, kh, ranks, HBS leaf size and probe vectors for both.

Reported per geometry and map:
  * sizes, and whether source and target points line up: the HBS tree is
    built from ONE point set (stMap.XXI, the source face points) and the same
    permutation is applied to the samples of both sides, so source dof j must
    sit at the cross-section position of target dof j;
  * adjoint consistency of the exact map (S^T is used for the Z = S^T Psi
    samples): |<S v, w> - <v, S^T w>| / (|S v| |w|);
  * where a column of S peaks: for a few source dofs, the target dof with the
    largest |S e_j|, its distance to the same reference point and to the
    physically closest point (the reference point rotated by -/+ kappa H for
    the left/right map; no rotation for the cuboid);
  * for each rank: compression time and the relative errors of S and S^T on
    fresh random vectors.
With both geometries: the relative difference of the exact twisted and cuboid
maps on the same probe vectors (same nodes, same order), per side.

Accuracy (end of the test): Dirichlet data on the whole boundary of the double
slab from the real part of a sum of free-space Green's functions,
cos(kh r)/(4 pi r), with the same NSRC sources for both geometries, outside both
double slabs (distance to the beam axis (y, z) = (1/2, 1/2) in [RMIN, RMAX],
x within XWIN of the slab centre).  The central-interface solution
    u_c = -(K_l g_l + K_r g_r + w_gb),   w_gb = (A_ii^{-1} A_ib[:, Igb] g_gb)[Ic]
is compared with the exact values: uncompressed (exact maps) and compressed
(K_l, K_r replaced by their HBS approximations, for every rank; the wall term
w_gb stays exact, as in oms' local rhs).  Error: max |u_c - u| / max |u|.

Defaults: kh = 30, L = 10, one rotation, p = 10, nleaf 2 32 32.
    python test/direct-solve/twistedBeamSingleSlabTest.py --p 10 --Ns 128 \
        --nleaf 2 32 32 --rk 100 200 400 --leaf-size 800
"""
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import torch
import solver.solver as solverWrap
import matAssembly.matAssembler as mA
import multislab.oms as oms
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo
import geometry.geom_3D.twistedBeam as beam
from geometry.geom_3D.cuboid import Cuboid

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--p", type=int, default=10,
                    help="Gauss-Legendre interface nodes per face direction; HPS leaf order p+1 (default 10)")
parser.add_argument("--Ns", type=int, default=128,
                    help="number of single slabs; H = L/Ns (default 128)")
parser.add_argument("--nleaf", type=int, nargs=3, default=[2, 32, 32], metavar=("NX", "NY", "NZ"),
                    help="HPS leaves per double slab in x, y, z (default 2 32 32)")
parser.add_argument("--rk", type=int, nargs="+", default=[100, 200, 400],
                    help="HBS rank(s); several values give a convergence sweep (default 100 200 400)")
parser.add_argument("--leaf-size", type=int, default=None,
                    help="HBS leaf size (default 8 p^2, as in twistedBeamTest.py)")
parser.add_argument("--geometry", choices=["both", "twisted", "cuboid"], default="both",
                    help="twisted beam, cuboid, or both side by side (default both)")
parser.add_argument("--kh", type=float, default=30., help="wavenumber (default 30)")
parser.add_argument("--L", type=float, default=10., help="beam / cuboid length (default 10)")
parser.add_argument("--nrot", type=int, default=1, help="full rotations of the twisted beam over L (default 1)")
parser.add_argument("--side", choices=["l", "r", "both"], default="both", help="which slab map(s) (default both)")
parser.add_argument("--nprobe", type=int, default=20, help="random probe vectors for the errors (default 20)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="HPS leaf computations on cuda (reduced_gpu) or cpu (default: cuda if available)")
args = parser.parse_args()

np.random.seed(args.seed)
kh = args.kh
geometries = ["twisted", "cuboid"] if args.geometry == "both" else [args.geometry]
side_list = ["l", "r"] if args.side == "both" else [args.side]

# --------------------------------------------------------------------------
# Twisted beam: Helmholtz transformed to the reference box
# --------------------------------------------------------------------------
beam.set_params(args.L, args.nrot)

def bfield(p, kh):
    return -kh*kh*torch.ones_like(p[:, 0])

def twisted_pdo():
    param_geom = beam.param_geom(jax_avail=False, torch_avail=True, hpsalt=True)
    Helm = param_geom.transform_helmholtz_pdo(bfield, kh)
    # hpsmultidomain's transform_helmholtz_pdo forms the mixed coefficients
    # with np.multiply, which fails on CUDA tensors (reduced_gpu).  Same
    # coefficients, 2 sum_k dy_i/dz_k dy_j/dz_k, with device-agnostic products.
    _dy = dict(zip(["y1_d1", "y1_d2", "y1_d3", "y2_d1", "y2_d2", "y2_d3", "y3_d1", "y3_d2", "y3_d3"],
                   param_geom.yy_deriv[:9]))
    def _mixed(i, j):
        pairs = [(_dy[f"y{i}_d{k}"], _dy[f"y{j}_d{k}"]) for k in (1, 2, 3)]
        pairs = [(f, g) for f, g in pairs if f is not None and g is not None]
        def cij(xx):
            yy = param_geom.parameter_map(xx)
            return sum(2*f(yy)*g(yy) for f, g in pairs)
        return cij if pairs else None
    Helm.c12, Helm.c13, Helm.c23 = _mixed(1, 2), _mixed(1, 3), _mixed(2, 3)
    return Helm

# --------------------------------------------------------------------------
# Cuboid: plain Helmholtz, c12 = 0 only to select Gauss-Legendre faces
# --------------------------------------------------------------------------
def cuboid_pdo():
    one = lambda xx: torch.ones_like(xx[:, 0])
    zero = lambda xx: torch.zeros_like(xx[:, 0])
    return hps_pdo.PDO_3d(c11=one, c22=one, c33=one,c12=zero,
                          c=lambda xx: -kh*kh*torch.ones_like(xx[:, 0]))

cuboid = Cuboid(args.L, 1., 1.)
setups = {
    "twisted": dict(pdo=twisted_pdo, dslabs=beam.dSlabs,
                    gb=lambda p: beam.gb(p, jax_avail=False, torch_avail=True),
                    kappa=beam.kappa),
    "cuboid":  dict(pdo=cuboid_pdo, dslabs=cuboid.dSlabs,
                    gb=lambda p: cuboid.gb(p, jax_avail=False, torch_avail=True),
                    kappa=0.),
}

# --------------------------------------------------------------------------
# Common discretization
# --------------------------------------------------------------------------
H = args.L/args.Ns
p = args.p
nleaf = np.array(args.nleaf)
a = np.array([2*H, 1., 1.])/(2*nleaf)
p_disc = p + 2                      # Gauss-Legendre faces (mixed terms): q = p
leaf_size = 8*p*p if args.leaf_size is None else args.leaf_size
reduced_gpu = torch.device(args.device).type == 'cuda'
opts = solverWrap.solverOptions('hpsalt', [p_disc]*3, a, reduced_gpu=reduced_gpu,
                                use_ctxT=False, mumps_stats=True)

print(f"L = {args.L:g}, cross-section 1 x 1; kh = {kh:g} (wavelength {2*np.pi/kh:.4f})")
print(f"twisted beam: nrot = {beam.nrot:g} (kappa = {beam.kappa:.4f}); "
      f"twist over H: kappa H = {np.degrees(beam.kappa*H):.3f} deg")
print(f"Ns = {args.Ns} single slabs (H = {H:.6g}), {args.Ns-1} double slabs")
print(f"HPS leaves per double slab {tuple(int(n) for n in nleaf)}, leaf order {p_disc}, "
      f"{p}x{p} Gauss-Legendre nodes per face; device {args.device}")
print(f"HBS: leaf size {leaf_size}, ranks {args.rk}; geometries {geometries}")


def rot(P, ang):
    """Rotate cross-section points (u, v) about (1/2, 1/2) by ang."""
    c, s = np.cos(ang), np.sin(ang)
    A, B = P[:, 0]-0.5, P[:, 1]-0.5
    return np.stack([0.5 + c*A - s*B, 0.5 + s*A + c*B], 1)


def rel(X, Y):
    return np.linalg.norm(X-Y)/np.linalg.norm(Y)


# Green's function sources for the accuracy comparison (shared by both geometries)
NSRC, RMIN, RMAX, XWIN = 10, 0.75, 1.25, 0.5
sources = None

def make_sources(xc):
    rng = np.random.default_rng(args.seed + 7)
    r = rng.uniform(RMIN, RMAX, NSRC)          # > sqrt(2)/2: outside every cross-section
    phi = rng.uniform(0., 2*np.pi, NSRC)
    src = np.stack([xc + rng.uniform(-XWIN, XWIN, NSRC),
                    0.5 + r*np.cos(phi), 0.5 + r*np.sin(phi)], 1)
    return src, rng.uniform(-1., 1., NSRC)

def u_exact(Z):
    """Sum of real Green's functions at physical points Z (n, 3)."""
    src, w = sources
    u = np.zeros(Z.shape[0])
    for wk, sk in zip(w, src):
        r = np.linalg.norm(Z - sk, axis=1)
        u += wk*np.cos(kh*r)/(4*np.pi*r)
    return u

def phys_twisted(P):
    P = np.asarray(oms._host_ndarray(P))
    return np.stack([beam.z1(P, False), beam.z2(P, False), beam.z3(P, False)], 1)

setups["twisted"]["phys"] = phys_twisted
setups["cuboid"]["phys"] = lambda P: np.asarray(oms._host_ndarray(P))


probes = {}          # side -> (V, W, E-picks), shared by both geometries
results = {}         # geometry -> side -> dict
for geo in geometries:
    S = setups[geo]
    dSlabs, connectivity, Hg = S["dslabs"](args.Ns)
    assert np.isclose(Hg, H)
    print(f"\n" + "#"*78 + f"\n# {geo.upper()}\n" + "#"*78)
    OMS = oms.oms(dSlabs, S["pdo"](), S["gb"], opts, connectivity, stiff_mat_const=True,
                  constructHBS=True, keepLU=False, keepDense=False)
    tic = time.time()
    solver, Il, Ir, Ic, XXi, pts_l, pts_r, tDisc = OMS._reference_faces(dbg=0)
    ref = OMS._reference_index()
    print(f"reference double slab {ref}: x in [{dSlabs[ref][0][0]:.6g}, {dSlabs[ref][1][0]:.6g}], "
          f"discretized + factorized in {time.time()-tic:.2f} s")
    print(f"Aii {solver.solver_ii.shape[0]} unknowns; |Ic| = {len(Ic)}, |Il| = {len(Il)}, |Ir| = {len(Ir)}")

    # accuracy set-up: Dirichlet data on the whole slab boundary
    xc = 0.5*(dSlabs[ref][0][0] + dSlabs[ref][1][0])
    if sources is None:
        sources = make_sources(xc)
        print(f"accuracy: {NSRC} sources, distance to the beam axis "
              f"[{RMIN}, {RMAX}], x in [{xc-XWIN:.4g}, {xc+XWIN:.4g}]")
    _, XXb, _, _ = OMS._slab_solver(ref)
    _, _, _, Igb, _, XXb, _, _ = OMS._slab_indices(ref, solver, XXb, XXi)
    phys = S["phys"]
    g_all = u_exact(phys(XXb))                                   # data on all of XXb
    u_c = u_exact(phys(np.asarray(oms._host_ndarray(XXi))[Ic]))  # exact on the interface
    u_disc = -np.asarray(oms._host_ndarray(solver.solver_ii @ (solver.Aib @ g_all))).reshape(-1)[Ic]
    g_side = {"l": g_all[Il], "r": g_all[Ir]}
    dH = {rk: np.zeros(len(Ic)) for rk in args.rk}               # sum over sides of (H g - K g)
    print(f"boundary points: {len(XXb)} ({len(Il)} left, {len(Ir)} right, {len(Igb)} wall)")

    sides = {"l": (Il, pts_l, "LEFT", -1.), "r": (Ir, pts_r, "RIGHT", +1.)}
    results[geo] = {}
    for side in side_list:
        J, pts, label, sgn = sides[side]
        st = OMS._stmap(Ic, J, pts, XXi, solver)
        # stMap(A, XXI, XXJ): XXI = source face points (the HBS tree is built
        # on these), XXJ = target (central interface) points
        XS = np.asarray(oms._host_ndarray(st.XXI))[:, 1:]   # source cross-section coordinates (u, v)
        XT = np.asarray(oms._host_ndarray(st.XXJ))[:, 1:]   # target cross-section coordinates
        m, n = st.A.shape
        print(f"\n==================== {geo} {label} map: {m} x {n} ====================")

        if side not in probes:
            rng = np.random.default_rng(args.seed + (0 if side == "l" else 1))
            picks = [int(np.argmin(np.sum((XS - c)**2, 1))) for c in
                     ([0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.1, 0.9], [0.9, 0.9])]
            probes[side] = dict(v=rng.standard_normal((n, 3)), w=rng.standard_normal((m, 3)),
                                V=rng.standard_normal((n, args.nprobe)),
                                W=rng.standard_normal((m, args.nprobe)), picks=picks)
        P = probes[side]

        # (1) source / target alignment (one permutation for both sides)
        same_n = (m == n)
        d_order = np.max(np.abs(XT - XS)) if same_n else np.inf
        print(f"[order] source dof j at the cross-section position of target dof j: "
              f"max |(u,v)_T - (u,v)_S| = {d_order:.3e}" + ("" if same_n else "  (m != n)"))

        # (2) adjoint consistency of the exact map
        Sv = st.A @ P["v"]; STw = st.A.T @ P["w"]
        adj = np.abs(np.sum(Sv*P["w"], 0) - np.sum(P["v"]*STw, 0)) / \
            (np.linalg.norm(Sv, axis=0)*np.linalg.norm(P["w"], axis=0))
        print(f"[adjoint] |<Sv,w> - <v,S^T w>| / (|Sv||w|) = {adj.max():.3e}")

        # (3) where do columns of S peak?
        ang = sgn*S["kappa"]*H
        E = np.zeros((n, len(P["picks"]))); E[P["picks"], np.arange(len(P["picks"]))] = 1.
        SE = st.A @ E
        print(f"[peak]  rotation to the physically closest point: {np.degrees(ang):+.3f} deg")
        print(f"        {'source (u,v)':>18} {'argmax target (u,v)':>22} {'dist same ref pt':>17} "
              f"{'dist rotated pt':>16}")
        for k, j in enumerate(P["picks"]):
            t = np.argmax(np.abs(SE[:, k]))
            rp = rot(XS[j:j+1], ang)[0]
            print(f"        ({XS[j,0]:.3f}, {XS[j,1]:.3f})       ({XT[t,0]:.3f}, {XT[t,1]:.3f})     "
                  f"{np.linalg.norm(XT[t]-XS[j]):17.3e} {np.linalg.norm(XT[t]-rp):16.3e}")

        # (4) HBS compression for each rank
        SV = st.A @ P["V"]; STW = st.A.T @ P["W"]
        Kg = np.asarray(st.A @ g_side[side]).reshape(-1)
        rows = []
        for rk in args.rk:
            assembler = mA.rkHMatAssembler(leaf_size, rk, ndim=3)
            tic = time.time()
            mat = assembler.assemble(st, dbg=0)
            t_tot = time.time()-tic
            HV = np.asarray(oms._host_ndarray(mat @ P["V"]))
            HTW = np.asarray(oms._host_ndarray(mat.T @ P["W"]))
            e_f, e_t = rel(HV, SV), rel(HTW, STW)
            Hg = np.asarray(oms._host_ndarray(mat @ g_side[side][:, None])).reshape(-1)
            dH[rk] += Hg - Kg
            rows.append((rk, assembler.stats.timeSample, assembler.stats.timeCompress, t_tot,
                         assembler.stats.nbytes/(8.*m*n), e_f, e_t))
            print(f"[HBS] rank {rk:5d}: rel err S {e_f:.3e}, S^T {e_t:.3e}  "
                  f"(sample {assembler.stats.timeSample:.2f} s, compress {assembler.stats.timeCompress:.2f} s)")
            if hasattr(mat, "evict"):
                mat.evict()
            del mat
        results[geo][side] = dict(label=label, order=d_order, adjoint=adj.max(), rows=rows,
                                  SV=SV, STW=STW, SE=SE, XS=XS, XT=XT)
        del st
    nrm = np.max(np.abs(u_c))
    results[geo]["acc"] = dict(
        exact=np.max(np.abs(u_disc - u_c))/nrm,
        hbs={rk: np.max(np.abs(u_disc - dH[rk] - u_c))/nrm for rk in args.rk})
    print(f"[accuracy] central interface, max |u_c - u| / max |u|: uncompressed "
          f"{results[geo]['acc']['exact']:.3e}; " +
          ", ".join(f"rank {rk}: {e:.3e}" for rk, e in results[geo]["acc"]["hbs"].items()))
    OMS.close()
    del OMS, solver

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
print("\n" + "="*78)
print(f"SUMMARY  kh = {kh:g}, Ns = {args.Ns} (H = {H:.6g}), twisted nrot = {beam.nrot:g} "
      f"(kappa H = {np.degrees(beam.kappa*H):.3f} deg), p = {p}, "
      f"nleaf {tuple(int(n) for n in nleaf)}, HBS leaf size {leaf_size}")
for geo in geometries:
    for side in side_list:
        r = results[geo][side]
        print(f"\n{geo} {r['label']}: source/target order mismatch {r['order']:.2e}, "
              f"adjoint error {r['adjoint']:.2e}")
        print(f"  {'rank':>6} {'sample[s]':>10} {'compress[s]':>12} {'total[s]':>9} {'mem/dense':>10} "
              f"{'err S':>10} {'err S^T':>10}")
        for rk, ts, tc, tt, ratio, ef, et in r["rows"]:
            print(f"  {rk:6d} {ts:10.2f} {tc:12.2f} {tt:9.2f} {ratio:10.3e} {ef:10.3e} {et:10.3e}")

if len(geometries) == 2:
    print("\nTWISTED vs CUBOID exact slab maps (same nodes, same order, same probe vectors):")
    print(f"  {'map':>6} {'node mismatch':>14} {'|S_tw V - S_cu V|/|S_cu V|':>27} "
          f"{'|S_tw^T W - S_cu^T W|/|S_cu^T W|':>33} {'|S_tw E - S_cu E|/|S_cu E|':>27}")
    for side in side_list:
        tw, cu = results["twisted"][side], results["cuboid"][side]
        dnode = max(np.max(np.abs(tw["XS"]-cu["XS"])), np.max(np.abs(tw["XT"]-cu["XT"])))
        print(f"  {tw['label']:>6} {dnode:14.2e} {rel(tw['SV'], cu['SV']):27.3e} "
              f"{rel(tw['STW'], cu['STW']):33.3e} {rel(tw['SE'], cu['SE']):27.3e}")

print("\nACCURACY at the central interface (same Green's function sources for both geometries),")
print("max |u_c - u| / max |u|" + ("" if len(side_list) == 2 else
      f"  (only the {side_list[0]} map compressed; the other side exact)"))
print(f"  {'geometry':>9} {'uncompressed':>13}" + "".join(f"{'rank '+str(rk):>12}" for rk in args.rk))
for geo in geometries:
    acc = results[geo]["acc"]
    print(f"  {geo:>9} {acc['exact']:13.3e}" + "".join(f"{acc['hbs'][rk]:12.3e}" for rk in args.rk))
