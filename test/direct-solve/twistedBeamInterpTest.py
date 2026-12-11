"""
Small-scale check of multislab.interpHPSSlabs on the twisted beam.

Builds a small OMS problem (LU operator only), solves the interface system
with GMRES, and evaluates the volume solution on the plotting planes of
twistedBeamTest with
    (a) interpHPSSlabs.interp  (covering slabs, only the boxes with points)
    (b) OMS.interp             (every slab lifted to its full volume grid)
Both are compared with the exact solution (bc is a sum of point sources
outside the beam, hence an exact Helmholtz solution), then the field plot is
written to this folder (twistedBeamInterpTest_field.png).
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import scipy
from packaging.version import Version
from scipy.sparse.linalg import gmres

import solver.solver as solverWrap
import multislab.oms as oms
import multislab.interpHPSSlabs as interpHPSSlabs
import geometry.geom_3D.twistedBeam as beam
import twistedBeamPlot

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# small problem: 2 wavelengths per unit length, beam of length 2, one turn,
# leaf boxes 1/8 x 1/8 x 1/8 (twistedBeamTest: 1/8 x 1/16 x 1/16, kh = 8 pi)
kh = 2*2*np.pi
beam.set_params(2, 1)
N = 16                  # slabs (N-1 double slabs), H = 1/8
p = 8
nyz = 8                 # leaf boxes per cross-section direction

param_geom = beam.param_geom(jax_avail=False, torch_avail=True, hpsalt=True)
Helm = param_geom.transform_helmholtz_pdo(lambda q, kh: -kh*kh*torch.ones_like(q[:, 0]), kh)

rng = np.random.default_rng(0)
src_r = rng.uniform(1., 1.5, 10)
src_phi = rng.uniform(0., 2*np.pi, 10)
src = np.stack([rng.uniform(0., beam.L, 10),
                0.5 + src_r*np.cos(src_phi),
                0.5 + src_r*np.sin(src_phi)], axis=1)
src_w = rng.uniform(-1., 1., 10)


def u_phys(z):
    u = np.zeros(z.shape[0])
    for w, s in zip(src_w, src):
        r = np.linalg.norm(z-s, axis=1)
        u += w*np.cos(kh*r)/(4*np.pi*r)
    return u


def bc(q):
    q = q.detach().cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
    return u_phys(twistedBeamPlot.to_phys(q))


dSlabs, connectivity, H = beam.dSlabs(N)
a = np.array([H/2, 1/(2*nyz), 1/(2*nyz)])
opts = solverWrap.solverOptions('hpsalt', [p+2]*3, a, reduced_gpu=False, use_ctxT=False)
gb = lambda q: beam.gb(q, jax_avail=False, torch_avail=True)

tic = time.time()
OMS = oms.oms(dSlabs, Helm, gb, opts, connectivity, stiff_mat_const=True,
              constructHBS=False, keepLU=True, keepDense=False)
Stot, rhs = OMS.construct_Stot_and_rhstot(bc, None)
print("OMS built in %.2f s, Ntot = %d" % (time.time()-tic, OMS.Ntot))

tol_kw = {"rtol": 1e-10} if Version(scipy.__version__) >= Version("1.12") else {"tol": 1e-10}
tic = time.time()
uhat, info = gmres(Stot, rhs, restart=500, maxiter=2, **tol_kw)
u_ex = OMS.interface_values(bc)
print("GMRES (unpreconditioned) %.2f s, info = %d, interface err (inf) = %.3e"
      % (time.time()-tic, info, np.linalg.norm(uhat-u_ex, np.inf)))

# evaluation points: the plotting planes y = .5, z = .5 (reference frame)
ppw = 10
r = np.sqrt(.5)
lam = 2*np.pi/kh
X, T = np.meshgrid(np.linspace(0., beam.L, int(np.ceil(beam.L/lam*ppw))+1),
                   np.linspace(.5-r, .5+r, int(np.ceil(2*r/lam*ppw))+1), indexing='ij')
C = np.full_like(X, .5)
refs = []
for Q in (np.stack([X, C, T], -1), np.stack([X, T, C], -1)):
    q = Q.reshape(-1, 3)
    ref = np.stack([beam.y1(q, False), beam.y2(q, False), beam.y3(q, False)], -1)
    ins = np.all((ref[:, 1:] >= -1e-12) & (ref[:, 1:] <= 1+1e-12), axis=1)
    refs.append(ref[ins])
pts = np.concatenate(refs)
ex = bc(pts)

tic = time.time()
v_new, inf_new = interpHPSSlabs.interp(OMS, uhat, pts, return_info=True, dbg=1)
t_new = time.time()-tic
tic = time.time()
v_old = OMS.interp(pts, uhat)
t_old = time.time()-tic

nb = int(np.prod(OMS._lu_handles[0].get().interp_state.hps.n.numpy()))
print()
print("points                        = %d" % len(pts))
print("slabs used new / old          = %d / %d" % (len(inf_new['slabs']), len(np.unique(
    oms._owners(pts, *oms._slab_bounds(dSlabs))))))
print("boxes solved new / old        = %d / %d" % (sum(inf_new['boxes'].values()),
                                                    nb*len(dSlabs)))
print("time new / old [s]            = %.3f / %.3f" % (t_new, t_old))
print("  new: skeleton %.3f, leaf %.3f, interp %.3f"
      % (inf_new['t_skeleton'], inf_new['t_leaf'], inf_new['t_interp']))
print("max |new - exact| / max|exact|= %.3e" % (np.max(np.abs(v_new-ex))/np.max(np.abs(ex))))
print("max |old - exact| / max|exact|= %.3e" % (np.max(np.abs(v_old-ex))/np.max(np.abs(ex))))
print("max |new - old|   / max|exact|= %.3e" % (np.max(np.abs(v_new-v_old))/np.max(np.abs(ex))))
assert np.all(np.isfinite(v_new))

# exact interface solution -> isolates the local solves + interpolation
v_ex = interpHPSSlabs.interp(OMS, u_ex, pts)
print("with exact uhat: max err / max|exact| = %.3e" % (np.max(np.abs(v_ex-ex))/np.max(np.abs(ex))))

tic = time.time()
twistedBeamPlot.plot_field(OMS, uhat, kh, H,
                           fname=os.path.join(OUT_DIR, 'twistedBeamInterpTest_field.png'))
print("field plot time = %.2f s" % (time.time()-tic))
