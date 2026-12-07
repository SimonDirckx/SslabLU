"""
OMS on the twisted square beam (geometry/geom_3D/twistedBeam.py): LU and HBS
slab operators, with the red-black HBS solver as a GMRES preconditioner.

Adapted from cube.py.  Helmholtz -Lap u - kh^2 u = 0 is transformed to the
reference box [0,L] x [0,1] x [0,1] (PDO_3d in reference coordinates).  The
transformed operator has mixed terms, so hpsmultidomain uses Gauss-Legendre
leaf faces (q = leaf order - 1); the leaf order is p + 1 so that every face
carries p x p interface nodes, as in cube.py.

The coefficients of the transformed operator depend only on the
cross-section reference coordinates (the twist alpha(x) drops out of
J J^T), so every double slab has the same local operator: stiff_mat_const
and constant_blocks are kept as in cube.py.

The Dirichlet data is the real part of a sum of 10 free-space Green's
functions, cos(kh r) / (4 pi r), with sources a short distance outside the
beam; the interface solution is compared to this exact solution.

Example (small):
    python test/direct-solve/twistedBeamTest.py --H 0.625 --kh 5 --p 6 \
        --nleaf 8 4 4 --rk0 30 --step 30

The red-black solver needs L/H = 2^l or 2^l + 1 slabs.  The twist (kappa = pi
for the defaults L = 10, nrot = 5) must be resolved along x: leaves much longer
than ~0.15 in x lose accuracy quickly (2 x 8 x 8 leaves per double slab of
width 1.25 at p = 4 give O(1) errors).
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import direct_solve.omsdirectsolveHBS_torch_new2 as omsdirectHBS_new
from direct_solve.omsdirectsolveHBS_torch_new2 import rkStrat as rkStrat_new
import torch
import scipy
# oms packages
import solver.solver as solverWrap
import matAssembly.matAssembler as mA
import multislab.oms as oms
import time
import geometry.geom_3D.twistedBeam as beam
from packaging.version import Version
from scipy.sparse.linalg import LinearOperator, gmres


parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--H", type=float, default=0.625,
                    help="single-slab width in x; L/H must be an integer (default 0.625; red-black needs L/H = 2^l or 2^l + 1)")
parser.add_argument("--kh", type=float, default=10.,
                    help="wavenumber (default 10)")
parser.add_argument("--p", type=int, default=8,
                    help="Gauss-Legendre interface nodes per face direction; HPS leaf order p+1 (default 8)")
parser.add_argument("--nleaf", type=int, nargs=3, default=[8, 4, 4], metavar=("NX", "NY", "NZ"),
                    help="HPS leaves per double slab in x, y, z (default 8 4 4)")
parser.add_argument("--rk0", type=int, default=50, help="HBS rank of the input slab operators (default 50)")
parser.add_argument("--step", type=int, default=50,
                    help="rank increment per level of the red-black solver (default 50)")
parser.add_argument("--solver", choices=["rb"], default="rb",
                    help="direct solver used as preconditioner: rb = red-black (default)")
parser.add_argument("--L", type=float, default=beam.L, help="beam length (default %g)" % beam.L)
parser.add_argument("--nrot", type=int, default=beam.nrot,
                    help="full rotations of the cross-section over the beam (default %d)" % beam.nrot)
parser.add_argument("--nsrc", type=int, default=10, help="number of Green's function sources (default 10)")
parser.add_argument("--rmin", type=float, default=1.0,
                    help="min source distance to the beam axis (cross-section circumradius 0.707; default 1.0)")
parser.add_argument("--rmax", type=float, default=1.5,
                    help="max source distance to the beam axis (default 1.5)")
parser.add_argument("--seed", type=int, default=0, help="seed for the source placement (default 0)")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="compute device of the red-black solver (default: cuda if available)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Local discretization: 'hps' (hpsalt) only; SOMS has no mapped geometry here
# ---------------------------------------------------------------------------
SOLVER = 'hps'


class gmres_info(object):
    def __init__(self, disp=False):
        self._disp = disp
        self.niter = 0
        self.resList=[]
    def __call__(self, rk=None):
        self.niter += 1
        self.resList+=[rk]
        if self._disp:
            print('iter %3i\trk = %s' % (self.niter, str(rk)))

beam.set_params(args.L, args.nrot)
kh = args.kh

# Helmholtz -Lap u - kh^2 u = 0 on the twisted beam, transformed to the
# reference box (hps form, PDO_3d in reference coordinates)
def bfield(p,kh):
    return -kh*kh*torch.ones_like(p[:,0])
param_geom = beam.param_geom(jax_avail=False,torch_avail=True,hpsalt=True)
Helm = param_geom.transform_helmholtz_pdo(bfield,kh)

# hpsmultidomain's transform_helmholtz_pdo forms the mixed coefficients with
# np.multiply, which fails on CUDA tensors (reduced_gpu).  Same coefficients,
# 2 sum_k dy_i/dz_k dy_j/dz_k, with device-agnostic products.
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

# nsrc point sources in PHYSICAL space, a distance in [rmin, rmax] from the
# beam axis (y, z) = (1/2, 1/2), x in [0, L]; weights in [-1, 1]
rng = np.random.default_rng(args.seed)
src_r   = rng.uniform(args.rmin, args.rmax, args.nsrc)
src_phi = rng.uniform(0., 2*np.pi, args.nsrc)
src = np.stack([rng.uniform(0., beam.L, args.nsrc),
                0.5 + src_r*np.cos(src_phi),
                0.5 + src_r*np.sin(src_phi)], axis=1)
src_w = rng.uniform(-1., 1., args.nsrc)

def bc(p):
    # p are reference points, mapped to the beam first
    p = p.detach().cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
    z = np.stack([beam.z1(p,False),beam.z2(p,False),beam.z3(p,False)],axis=-1)
    u = np.zeros(z.shape[0])
    for w, s in zip(src_w, src):
        r = np.linalg.norm(z-s, axis=1)
        u += w*np.cos(kh*r)/(4*np.pi*r)
    return u


N = int(round(beam.L/args.H))
if not np.isclose(N*args.H, beam.L):
    raise ValueError("L/H = %g/%g is not an integer" % (beam.L, args.H))
nif = N - 1     # interfaces = double slabs
if args.solver == "rb" and not (nif > 0 and ((nif+1) & nif == 0 or nif & (nif-1) == 0)):
    raise ValueError("red-black solver needs 2^l - 1 or 2^l interfaces, i.e. N = L/H = 2^l or "
                     "2^l + 1 slabs; got N = %d (%d interfaces)" % (N, nif))
dSlabs,connectivity,H = beam.dSlabs(N)
p = args.p
nleaf = np.array(args.nleaf)
a = np.array([2*H,1.,1.])/(2*nleaf)     # hps leaf half-widths

if SOLVER == 'hps':
    p_disc = p + 1 # Gauss-Legendre faces (mixed terms): q = p_disc - 1 = p
    reduced_gpu = torch.device(args.device).type == 'cuda'
    opts = solverWrap.solverOptions('hpsalt',[p_disc,p_disc,p_disc],a,reduced_gpu=reduced_gpu,use_ctxT=False,mumps_stats=True)
    pdo = Helm
    gb = lambda p :beam.gb(p,jax_avail=False,torch_avail=True)
else:
    raise ValueError("SOLVER must be 'hps', got %r" % (SOLVER,))
print("local solver = ", SOLVER)
print(f"twisted beam L = {beam.L:g}, nrot = {beam.nrot}; kh = {kh:g}; "
      f"N = {N} slabs (H = {H:g}), {len(dSlabs)} interfaces")
print(f"HPS leaves per double slab {tuple(int(n) for n in nleaf)}, leaf order {p_disc}, "
      f"{p}x{p} Gauss-Legendre nodes per face; rk0 = {args.rk0}, step = {args.step}")
print(f"{args.nsrc} sources at distance [{src_r.min():.2f}, {src_r.max():.2f}] from the beam axis")

rk0 = args.rk0
leaf_size = 8*p*p
assembler = mA.rkHMatAssembler(leaf_size,rk0,ndim=3)
tic_sys = time.time()
compare_input_hbs = True  # Optional old input-compression accuracy comparison.
OMS = oms.oms(dSlabs,pdo,gb,opts,connectivity,stiff_mat_const=True,constructHBS=compare_input_hbs,keepLU=True,keepDense=False)
print(solverWrap.mumps)                     # None -> fallback path
print("oms built")
Stot_lu,  rhstot_lu  = OMS.construct_Stot_and_rhstot(bc, assembler,dbg = 0)               # LU operator + LU rhs
print(OMS.localSolver.ctx)
print("sys mats done in ",time.time()-tic_sys,"s")
print("MUMPS COUNT = ",solverWrap.mumps_factorization_count())
Stot_HBS = OMS.global_operator('hbs') if compare_input_hbs else None
Ntot, nc = OMS.Ntot,OMS.nc
print("Ntot = ", Ntot, ", nc = ", nc)
assert nc == nleaf[1]*nleaf[2]*p*p, f"nc = {nc}, expected {nleaf[1]*nleaf[2]*p*p}"
step = args.step
strat = rkStrat_new.linear(rk0+step,step,skip_first_level=False)

compute_device = args.device
constant_blocks = True  # Constant interiors; non-cyclic boundary rows remain distinct.


def benchmark_clock():
    """Include completed GPU work in wall-clock measurements."""
    if torch.device(compute_device).type == 'cuda':
        torch.cuda.synchronize(torch.device(compute_device))
    return time.perf_counter()


# operator=None follows OMS: LU when retained, otherwise HBS.
# Set operator='hbs' explicitly to compare HBS-backed input (requires it built).
variants = {
    'rb': lambda: omsdirectHBS_new.RedBlackSolverHBS(
        strat, OMS, leaf_size=leaf_size,compute_device=compute_device, seed=None, dbg=1,
        normalized=False, constant_blocks=constant_blocks,operator="hbs"),
}
variants = {args.solver: variants[args.solver]}


def make_inv_op(rb):
    """Bind each preconditioner to its own solver."""
    return LinearOperator(shape=(Ntot, Ntot), matvec=rb.solve, dtype=np.float64)


solvers, Sinv_ops, factor_times, setup_times = {}, {}, {}, {}
for label, make_solver in variants.items():
    tic = benchmark_clock()
    rb = make_solver()
    setup_times[label] = benchmark_clock()-tic
    tic = benchmark_clock()
    rb.factorize()
    factor_times[label] = benchmark_clock()-tic
    print(f"input preparation time {label} = ", setup_times[label])
    print(f"construct + factor time {label} = ", factor_times[label])
    solvers[label] = rb
    Sinv_ops[label] = make_inv_op(rb)

# ---------------------------------------------------------------------------
# Apply timings (each solver warmed up before its timed apply)
# ---------------------------------------------------------------------------
v = np.random.standard_normal(size=(Ntot,))

apply_times = {}
for label, Sinv in Sinv_ops.items():
    solvers[label].solve(v) #warmup
    tic = benchmark_clock()
    w = Sinv@v
    apply_times[label] = benchmark_clock()-tic
    print(f"precond {label} apply time = ",apply_times[label])

tic = benchmark_clock()
w = Stot_lu@v
print("LU apply time = ", benchmark_clock()-tic)

# ---------------------------------------------------------------------------
# Accuracy: same test vector and same operator products for every solver
# ---------------------------------------------------------------------------
v = np.random.default_rng(0).standard_normal(Ntot)
y_hbs = Stot_HBS@v if Stot_HBS is not None else None
y_lu  = Stot_lu@v
err_hbs_vs_lu = None if y_hbs is None else np.linalg.norm(y_lu-y_hbs)/np.linalg.norm(y_lu)
if err_hbs_vs_lu is not None:
    print("HBS vs LU operator", err_hbs_vs_lu)

def accuracy_tests(Sinv, v, y_hbs, y_lu):
    """Compare against the original LU operator and optional input HBS operator."""
    nv = np.linalg.norm(v)
    y1 = Sinv@v; y2 = Sinv@v
    result = {
        "repeatability":         np.linalg.norm(y1-y2)/np.linalg.norm(y1),
        "precond vs LU (bwd)":   np.linalg.norm(v-Sinv@y_lu)/nv,
    }
    if y_hbs is not None:
        result["precond vs HBS"] = np.linalg.norm(v-Sinv@y_hbs)/nv
    return result

accuracy = {}
for label, Sinv in Sinv_ops.items():
    accuracy[label] = accuracy_tests(Sinv, v, y_hbs, y_lu)
    for name, val in accuracy[label].items():
        print(f"[{label}] {name}",val)


# Exact interface solution (sum of Green's functions) in OMS ordering.
u_exact = OMS.interface_values(bc)
u_exact_inf = np.linalg.norm(u_exact, np.inf)

def interface_error(x):
    """Relative max error of an interface solution against the exact one."""
    return np.linalg.norm(x - u_exact, np.inf)/u_exact_inf

# Direct solve with the preconditioner alone, then GMRES with it
tol_kw = {"rtol": 1e-9} if Version(scipy.__version__) >= Version("1.12") else {"tol": 1e-9}
for label, Sinv in Sinv_ops.items():
    accuracy[label]["direct interface error"] = interface_error(Sinv@rhstot_lu)
    info_cb = gmres_info(disp=True)
    tic = benchmark_clock()
    x, info = gmres(Stot_lu, rhstot_lu, M=Sinv, restart=100,maxiter=1,
                    callback=info_cb,callback_type='pr_norm', **tol_kw)
    gmres_time = benchmark_clock()-tic
    accuracy[label]["gmres iterations"] = info_cb.niter
    accuracy[label]["gmres time [s]"] = gmres_time
    accuracy[label]["gmres info"] = info
    accuracy[label]["gmres interface error"] = interface_error(x)
    print(f"[{label}] gmres iterations = {info_cb.niter} (info = {info}), "
          f"time = {gmres_time:.3e} s, "
          f"rel. interface error = {accuracy[label]['gmres interface error']:.3e} "
          f"(direct: {accuracy[label]['direct interface error']:.3e})")

# ---------------------------------------------------------------------------
# Side-by-side summary
# ---------------------------------------------------------------------------
labels = list(variants)
rows = [("input preparation [s]", setup_times),
        ("construct + factor [s]", factor_times),
        ("total setup [s]", {l: setup_times[l]+factor_times[l] for l in labels}),
        ("apply time [s]", apply_times)]
rows += [(name, {l: accuracy[l][name] for l in labels}) for name in accuracy[labels[0]]]
name_w = max(len(name) for name, _ in rows)
print()
print(f"local solver: {SOLVER}; twisted beam, kh = {kh:g}, H = {H:g}, p = {p}, "
      f"leaves {tuple(int(n) for n in nleaf)}, rk0 = {rk0}, step = {step}")
print(f"{'':<{name_w}}" + "".join(f"{l:>16}" for l in labels))
for name, vals in rows:
    print(f"{name:<{name_w}}" + "".join(f"{vals[l]:>16.3e}" for l in labels))
if err_hbs_vs_lu is not None:
    print(f"(HBS vs LU operator, solver-independent: {err_hbs_vs_lu:.3e})")
print("(interface errors: max |u - u_exact| / max |u_exact| over all interface nodes)")
