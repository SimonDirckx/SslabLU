import numpy as np
#import direct_solve.omsdirectsolveHBS_torch as omsdirectHBS
import direct_solve.omsdirectsolveHBS_torch_new2 as omsdirectHBS_new
import direct_solve.omsnormalized as omsnormalized
#from direct_solve.omsdirectsolveHBS_torch import rkStrat
from direct_solve.omsdirectsolveHBS_torch_new2 import rkStrat as rkStrat_new
from direct_solve.omsnormalized import rkStrat as rkStrat_normalized
import torch
import scipy
# oms packages
import solver.solver as solverWrap
import matAssembly.matAssembler as mA
import multislab.oms as oms
import solver.hpsmultidomain.hpsmultidomain.pdo as pdoalt
import time
import geometry.geom_3D.cuboid as cuboid
import geometry.geom_3D.twistedBeam as beam
import matAssembly.HBS.HBStorch as HBStorch
import matAssembly.HBS.HBStorch_new as HBStorch_new
import scipy.special as special
from packaging.version import Version
from scipy.sparse.linalg import LinearOperator, gmres
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from mpl_toolkits.mplot3d import proj3d


# ---------------------------------------------------------------------------
# Local discretization: 'hps' (hpsalt) or 'soms'
# ---------------------------------------------------------------------------
SOLVER = 'hps'
# Plot the computed field on the planes y = .5, z = .5 (volume, glued local
# solves) and x = L/2 (interface solution) after the GMRES solve.
PLOT = True


def dense_to_linop(A):
    A = np.array(A)
    n = A.shape[0]
    lo = LinearOperator(
        shape=(n, n), dtype=A.dtype,
        matvec  = lambda v: A @ v,
        rmatvec = lambda v: A.T @ v,
        matmat  = lambda V: A @ V,
        rmatmat = lambda V: A.T @ V,
    )
    lo.solve = lambda v, mode='N': (
        np.linalg.solve(A, v) if mode == 'N' else np.linalg.solve(A.T, v)
    )
    lo.tree = lo.quad = None
    return lo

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


# ---------------------------------------------------------------------------
# Field plot
# ---------------------------------------------------------------------------
def lagrange_basis(nodes, t):
    """(len(t), len(nodes)) Lagrange basis on `nodes`, evaluated at t."""
    m = len(nodes)
    w = 1./np.prod(nodes[:,None]-nodes[None,:]+np.eye(m), axis=1)
    D = np.repeat((t[:,None]-nodes[None,:])[:,None,:], m, axis=1)
    D[:, np.arange(m), np.arange(m)] = 1.
    return np.prod(D, axis=2)*w


def eval_volume(OMS, uhat, pts):
    """
    Volume solution at reference points pts (n,3).  Each point belongs to the
    double slab whose centre is nearest in x; every needed slab is solved once
    (kept factorization + leaf solves) and its points are evaluated together by
    tensor-product Lagrange interpolation on their leaves.
    """
    nsl = len(OMS.slabList)
    owner = np.clip(np.rint(pts[:,0]/H).astype(int)-1, 0, nsl-1)
    out = np.full(len(pts), np.nan)
    for i, grid, offset, vals in OMS._slab_fields(uhat, np.unique(owner).tolist()):
        I = np.flatnonzero(owner == i)
        q = pts[I] if offset is None else pts[I]-offset     # solver's own frame
        XX = grid.XXfull
        n = grid.npan_dim; nb = int(np.prod(n)); P = XX.shape[0]//nb
        X0 = np.round(XX[:P], 12)                           # leaf 0 (tensor grid)
        nodes = [np.unique(X0[:,d]) for d in range(3)]
        perm = np.lexsort((X0[:,2], X0[:,1], X0[:,0]))
        F = np.asarray(vals).reshape(nb, P)[:,perm].reshape(nb, *[len(x) for x in nodes])
        lo = XX.min(axis=0); h = (XX.max(axis=0)-lo)/n
        ijk = np.clip(((q-lo)//h).astype(int), 0, n-1)
        leaf = (ijk[:,0]*n[1]+ijk[:,1])*n[2]+ijk[:,2]
        loc = q-ijk*h                                       # shifted into leaf 0
        B = [lagrange_basis(nodes[d], loc[:,d]) for d in range(3)]
        out[I] = np.einsum('nijk,ni,nj,nk->n', F[leaf], *B, optimize=True)
    return out


def quads(P, U):
    """Quads (and corner-averaged values) of a structured (m,n,3) surface,
    dropping quads with a NaN corner."""
    V = np.stack([P[:-1,:-1], P[1:,:-1], P[1:,1:], P[:-1,1:]], axis=2).reshape(-1,4,3)
    c = 0.25*(U[:-1,:-1]+U[1:,:-1]+U[1:,1:]+U[:-1,1:]).reshape(-1)
    ok = np.isfinite(c)
    return V[ok], c[ok]


def to_phys(p):
    return np.stack([beam.z1(p,False), beam.z2(p,False), beam.z3(p,False)], axis=-1)


class QuadFill3D(PathPatch):
    """3D quads (n,4,3) filled as one 2D path, projected at draw time: the
    union is painted once, so no seams between quads."""
    def __init__(self, quads3d, **kw):
        self._q = np.asarray(quads3d, dtype=float)
        self._codes = np.tile([Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
                              len(self._q))
        super().__init__(Path(np.zeros((len(self._codes), 2)), self._codes), **kw)

    def do_3d_projection(self):
        px, py, pz = proj3d.proj_transform(*self._q.reshape(-1, 3).T, self.axes.M)
        P2 = np.column_stack([px, py]).reshape(-1, 4, 2)
        self._path = Path(np.concatenate([P2, P2[:, :1]], axis=1).reshape(-1, 2), self._codes)
        return np.min(pz) if len(pz) else np.nan


def plot_field(OMS, uhat, ppw=10, line_alpha=.0, n_sections=1, face_alpha=0.0,
               face_color='0.6', fname='twistedBeam_field.png'):
    """
    u on the planes y = .5 and z = .5 (interior solution, ppw points per
    wavelength) and x = L/2 (interface solution on its own nodes), with the
    beam outline (corner curves, end caps, n_sections cross-sections) on top
    and the curved side faces filled with opacity face_alpha.
    """
    import matplotlib.pyplot as plt
    from matplotlib import colors, cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

    r = np.sqrt(.5)                          # half-diagonal of the cross-section
    lam = 2*np.pi/kh
    X, T = np.meshgrid(np.linspace(0., beam.L, int(np.ceil(beam.L/lam*ppw))+1),
                       np.linspace(.5-r, .5+r, int(np.ceil(2*r/lam*ppw))+1), indexing='ij')
    C = np.full_like(X, .5)
    planes = [np.stack([X, C, T], -1), np.stack([X, T, C], -1)]   # y = .5, z = .5

    # physical -> reference, keep points inside the beam, one evaluation pass
    refs, ins = [], []
    for Q in planes:
        q = Q.reshape(-1,3)
        ref = np.stack([beam.y1(q,False), beam.y2(q,False), beam.y3(q,False)], -1)
        refs.append(ref)
        ins.append(np.all((ref[:,1:] >= -1e-12) & (ref[:,1:] <= 1+1e-12), axis=1))
    vals = eval_volume(OMS, uhat, np.concatenate([r_[m] for r_, m in zip(refs, ins)]))
    Us, k = [], 0
    for Q, m in zip(planes, ins):
        U = np.full(m.shape, np.nan); U[m] = vals[k:k+m.sum()]; k += m.sum()
        Us.append(U.reshape(Q.shape[:2]))

    # x = L/2: interface solution, on its tensor grid of nodes
    j = int(round(beam.L/2/H))-1
    pc = OMS._slab_info[j].pts_c
    uc = np.asarray(uhat)[oms._as_index(OMS.glob_target_dofs[j])]
    o = np.lexsort((pc[:,2], pc[:,1]))
    nu = len(np.unique(np.round(pc[:,1], 12))); nv = len(pc)//nu
    assert nu*nv == len(pc), "interface nodes are not a tensor grid"
    planes.append(to_phys(pc[o]).reshape(nu, nv, 3)); Us.append(uc[o].reshape(nu, nv))

    # one collection, so the crossing planes are depth sorted per quad
    V, c = zip(*[quads(Q, U) for Q, U in zip(planes, Us)])
    V, c = np.concatenate(V), np.concatenate(c)
    vmax = np.percentile(np.abs(c), 99.5)
    norm = colors.Normalize(-vmax, vmax); cmap = plt.get_cmap('RdBu_r')
    fc = cmap(norm(c))

    # beam outline: 4 corner curves, end-cap squares and n_sections rotated
    # cross-section squares, drawn on top of the planes with opacity line_alpha
    xs = np.linspace(0., beam.L, 64*int(beam.nrot*beam.L)+1)
    sq = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]], dtype=float)  # closed unit square (u,v)
    lines = [to_phys(np.column_stack([xs, np.full_like(xs,u), np.full_like(xs,v)]))
             for u, v in sq[:4]]
    lines += [to_phys(np.column_stack([np.full(5,x0), sq]))
              for x0 in np.linspace(0., beam.L, n_sections+2)]         # ends + n_sections

    elev, azim = 25, -40
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(projection='3d')
    ax.computed_zorder = False                                   # draw by zorder
    ax.add_collection3d(Poly3DCollection(V, facecolors=fc, linewidths=0, antialiased=False, zorder=2))
    ax.add_collection3d(Line3DCollection(lines, colors='0.2', alpha=line_alpha, linewidths=0.8, zorder=4))
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
    ax.set_xlim(0, beam.L); ax.set_ylim(.5-r, .5+r); ax.set_zlim(.5-r, .5+r)
    ax.set_box_aspect((beam.L, 2*r, 2*r), zoom=1.3)
    ax.set_yticks([0, .5, 1]); ax.set_zticks([0, .5, 1])
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.view_init(elev=elev, azim=azim)

    # curved side faces between the corner curves, opacity face_alpha: the half
    # facing away from the camera under the planes, the facing half over them.
    # Each half is one projected 2D path (no seams between strips).
    Cc = np.stack(lines[:4], axis=1)                             # (nx, 4 corners, 3)
    Cn = np.roll(Cc, -1, axis=1)
    F = np.stack([Cc[:-1], Cn[:-1], Cn[1:], Cc[1:]], axis=2).reshape(-1, 4, 3)
    nf = np.cross(F[:,2]-F[:,0], F[:,3]-F[:,1])
    radial = F.mean(axis=1)-np.array([0., .5, .5]); radial[:,0] = 0.
    inward = np.sum(nf*radial, axis=1) < 0
    F[inward] = F[inward, ::-1]; nf[inward] *= -1                # outward, consistent winding
    e, a_ = np.deg2rad(elev), np.deg2rad(azim)                   # isotropic box: data-space eye
    front = nf @ np.array([np.cos(e)*np.cos(a_), np.cos(e)*np.sin(a_), np.sin(e)]) > 0
    for sel, z in ((~front, 1), (front, 3)):
        ax.add_patch(QuadFill3D(F[sel], facecolor=colors.to_rgba(face_color, face_alpha),
                                linewidth=0, zorder=z))
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='horizontal',
                 shrink=0.4, pad=0.0, label='u')
    ax.set_title('u on y = 0.5, z = 0.5 (interior) and x = %g (interface)' % (beam.L/2))
    fig.savefig(fname, dpi=200, bbox_inches='tight')
    print("field plot saved to", fname)
    return fig


kh = 4*2*np.pi #100 wavelengths along the beam

# hps form (hpsalt PDO_3d, torch points)
def c11(p):
    return torch.ones_like(p[:,0])
def c22(p):
    return torch.ones_like(p[:,1])
def c33(p):
    return torch.ones_like(p[:,2])
def c(p):
    return -kh*kh*torch.ones_like(p[:,0])

def bfield(p,kh):
    return -kh*kh*torch.ones_like(p[:,0])

beam.set_params(8,1)
param_geom = beam.param_geom(jax_avail=False,torch_avail=True,hpsalt=True)
Helm = param_geom.transform_helmholtz_pdo(bfield,kh)


rng = np.random.default_rng(0)
src_r   = rng.uniform(1., 1.5, 10)
src_phi = rng.uniform(0., 2*np.pi, 10)
src = np.stack([rng.uniform(0., beam.L, 10),
                0.5 + src_r*np.cos(src_phi),
                0.5 + src_r*np.sin(src_phi)], axis=1)
src_w = rng.uniform(-1., 1., 10)

def bc(p):
    # p are reference points, mapped to the beam first
    p = p.detach().cpu().numpy() if torch.is_tensor(p) else np.asarray(p)
    z = np.stack([beam.z1(p,False),beam.z2(p,False),beam.z3(p,False)],axis=-1)
    u = np.zeros(z.shape[0])
    for w, s in zip(src_w, src):
        r = np.linalg.norm(z-s, axis=1)
        u += w*np.cos(kh*r)/(4*np.pi*r)
    return u
N = 64
p = 8
if PLOT and N % 2:
    raise ValueError("PLOT needs an interface at x = L/2, i.e. N even (got N = %d)" % N)
dSlabs,connectivity,H = beam.dSlabs(N)
a = np.array([H/2,1/16,1/16])     # hps leaf half-widths

if SOLVER == 'hps':
    p_disc = p + 2 # To handle different conventions between hps and hpsalt
    opts = solverWrap.solverOptions('hpsalt',[p_disc,p_disc,p_disc],a,reduced_gpu=False,use_ctxT=False,mumps_stats=True)
    pdo = Helm
    gb = lambda p :beam.gb(p,jax_avail=False,torch_avail=True)
elif SOLVER == 'soms':
    # One SOMS box per hps leaf (box size 2a): 2 x 32 x 32 boxes per double
    # slab.  p Legendre points per face direction gives p*p dofs per face,
    # the same interface size as hpsalt with p_disc = p + 2.
    soms_tiling = (2, 32, 32)
    slab_ext = np.ptp(np.asarray(dSlabs[0], dtype=np.float64), axis=0)
    if not np.allclose(slab_ext, 2*a*np.array(soms_tiling)):
        raise ValueError("soms_tiling %s does not match a = %s on a slab of "
                         "extent %s; update soms_tiling"
                         % (soms_tiling, a, slab_ext))
    opts = solverWrap.solverOptions('soms',[p,p,p],tiling=soms_tiling)
    pdo = Helm_soms
    # SOMS dof coordinates are numpy arrays; go through the same torch path
    # of cube.gb as hps
    gb = lambda p :cube.gb(torch.as_tensor(p),jax_avail=False,torch_avail=True)
else:
    raise ValueError("SOLVER must be 'hps' or 'soms', got %r" % (SOLVER,))
print("local solver = ", SOLVER)

rk0 = 100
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
step = 50
strat = rkStrat_new.linear(rk0+step,step,skip_first_level=False)

# All three preconditioners sample the same original OMS operators.
compute_device = 'cpu'
constant_blocks = True  # Constant interiors; non-cyclic boundary rows remain distinct.
strat_normalized = rkStrat_normalized.linear(rk0+step, step, skip_first_level=False)


def benchmark_clock():
    """Include completed GPU work in wall-clock measurements."""
    if torch.device(compute_device).type == 'cuda':
        torch.cuda.synchronize(torch.device(compute_device))
    return time.perf_counter()


# operator=None follows OMS: LU when retained, otherwise HBS.
# Set operator='hbs' explicitly to compare HBS-backed input (requires it built).
variants = {
    'unnormalized': lambda: omsdirectHBS_new.RedBlackSolverHBS(
        strat, OMS, leaf_size=leaf_size,compute_device=compute_device, seed=None, dbg=1,
        normalized=False, constant_blocks=constant_blocks,operator="hbs")#,
    #'normalized': lambda: omsdirectHBS_new.RedBlackSolverHBS(
        #strat, OMS,leaf_size=leaf_size, compute_device=compute_device, seed=None, dbg=1,
        #normalized=True, constant_blocks=constant_blocks,operator="hbs"),
    #'new_normalized': lambda: omsnormalized.RedBlackSolverHBS(
        #strat_normalized, OMS,leaf_size=leaf_size, compute_device=compute_device,
        #work_device='cpu', seed=None, dbg=1, block_diagnostics=False,
        #sample_panel_cols=64, random_buffer_bytes=32 << 20,
        #constant_blocks=constant_blocks,operator="hbs"),
}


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

gInfo = gmres_info()
stol = 1e-10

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


# Exact manufactured trace in original OMS ordering, computed once outside timings.
u_exact = OMS.interface_values(bc)
u_exact_norm = np.linalg.norm(u_exact)

# GMRES iteration count with each solver as preconditioner
compare_unprec = False
if compare_unprec:
    tol_kw = {"rtol": 1e-7} if Version(scipy.__version__) >= Version("1.12") else {"tol": 1e-7}
    info_cb = gmres_info(disp=True)
    tic = benchmark_clock()
    x, info = gmres(Stot_lu, rhstot_lu, restart=2500,maxiter=1,
                    callback=info_cb, callback_type = 'pr_norm',**tol_kw)
    gmres_time = benchmark_clock()-tic
    interface_error = np.linalg.norm(x - u_exact,ord=np.inf)
    print("unprec gmres time = ",gmres_time)
    print("unprec gmres err = ",interface_error)
tol_kw = {"rtol": 1e-9} if Version(scipy.__version__) >= Version("1.12") else {"tol": 1e-9}
for label, Sinv in Sinv_ops.items():
    info_cb = gmres_info(disp=True)
    tic = benchmark_clock()
    x, info = gmres(Stot_lu, rhstot_lu, M=Sinv, restart=100,maxiter=1,
                    callback=info_cb,callback_type='pr_norm', **tol_kw)
    gmres_time = benchmark_clock()-tic
    interface_error = np.linalg.norm(x - u_exact,np.inf)
    relative_error = interface_error
    accuracy[label]["gmres iterations"] = info_cb.niter
    accuracy[label]["gmres time [s]"] = gmres_time
    accuracy[label]["gmres info"] = info
    accuracy[label]["gmres relative interface error"] = relative_error
    print(f"[{label}] gmres iterations = {info_cb.niter} (info = {info}), "
          f"time = {gmres_time:.3e} s, "
          f"true interface error = {relative_error:.3e}")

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
print(f"local solver: {SOLVER}")
print(f"{'':<{name_w}}" + "".join(f"{l:>16}" for l in labels))
for name, vals in rows:
    print(f"{name:<{name_w}}" + "".join(f"{vals[l]:>16.3e}" for l in labels))
if err_hbs_vs_lu is not None:
    print(f"(HBS vs LU operator, solver-independent: {err_hbs_vs_lu:.3e})")

if PLOT:
    tic = time.time()
    plot_field(OMS, x)
    print("field plot time = ", time.time()-tic)

#for slabInd in range(len(dSlabs)):
#    gc_HBS = uhat[slabInd*nc:(slabInd+1)*nc]
#    geom    = np.array(dSlabs[slabInd])
#    slab_i  = oms.slab(geom,lambda p : cube.gb(p,False,True))
#    solver  = oms.solverWrap.solverWrapper(opts)
#    solver.construct(geom,Helm,False,True)
#    Il,Ir,Ic,Igb,XXi,XXb = slab_i.compute_idxs_and_pts(solver)
#    XXc = XXi[Ic,:]
#    gc = bc(XXc).detach().cpu().numpy()
#    g_from_solver = -solver.solver_ii@(solver.Aib@(bc(XXb).detach().cpu().numpy()))
#    err = np.linalg.norm(gc_HBS-gc,ord=np.inf)
#    err_ii = np.linalg.norm(gc-g_from_solver[Ic],ord=np.inf)
#    err_HBS_vs_ii = np.linalg.norm(gc_HBS-g_from_solver[Ic],ord=np.inf)
#    print("===================LOCAL ERR===================")
#    print("err = ",err)
#    print("err_ii = ",err_ii)
#    print("err_HBS_vs_ii = ",err_HBS_vs_ii)
#    print("===============================================")
