"""
Twisted square beam, same interface/notation as twistedTorus.py.

Reference coordinates p = (x, u, v) in [0,L] x [0,1] x [0,1].
The unit-square cross-section is rotated about its centre (1/2,1/2) by an
angle alpha(x) = kappa*x, kappa = 2*pi*nrot/L, with nrot an integer number of
full rotations, so the face at x = L coincides with the face at x = 0.

Forward map z = Phi(p) (reference -> physical), a = u-1/2, b = v-1/2:
    z1 = x
    z2 = 1/2 + cos(alpha) a - sin(alpha) b
    z3 = 1/2 + sin(alpha) a + cos(alpha) b

Inverse map y = Phi^{-1}(q) (physical -> reference), alpha = kappa*q1,
A = q2-1/2, B = q3-1/2:
    y1 = q1
    y2 = 1/2 + cos(alpha) A + sin(alpha) B
    y3 = 1/2 - sin(alpha) A + cos(alpha) B
Derivatives (all others are zero):
    y1_d1   = 1
    y2_d1   =  kappa (y3-1/2),  y2_d2 = cos(alpha), y2_d3 = sin(alpha)
    y3_d1   = -kappa (y2-1/2),  y3_d2 = -sin(alpha), y3_d3 = cos(alpha)
    y2_d1d1 = -kappa^2 (y2-1/2)
    y3_d1d1 = -kappa^2 (y3-1/2)

Defaults L = 10, nrot = 5; change them with set_params(L=..., nrot=...).
The beam is not periodic: the end caps x = 0 and x = L are part of the
boundary and dSlabs follows the cube.py convention (-1 = no neighbour).
"""
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import torch

from solver.spectralmultidomain.hps.geom              import ParametrizedGeometry3D
from solver.hpsmultidomain.hpsmultidomain.geom import ParametrizedGeometry3D as ParametrizedGeometry3Dalt

L     = 10.
nrot  = 5
kappa = 2*np.pi*nrot/L
bnds  = [[0,0,0],[L,1.,1.]]


def set_params(L_new=10., nrot_new=5):
    """Set beam length L and (integer) number of full rotations nrot."""
    global L, nrot, kappa, bnds
    if int(nrot_new) != nrot_new:
        raise ValueError("nrot must be an integer")
    L     = float(L_new)
    nrot  = int(nrot_new)
    kappa = 2*np.pi*nrot/L
    bnds  = [[0,0,0],[L,1.,1.]]


####################################
#           NUMPY VERSION
####################################

def z1_np(p):
    return p[:,0]+0.

def z2_np(p):
    c = np.cos(kappa*p[:,0])
    s = np.sin(kappa*p[:,0])
    return 0.5 + c*(p[:,1]-0.5) - s*(p[:,2]-0.5)

def z3_np(p):
    c = np.cos(kappa*p[:,0])
    s = np.sin(kappa*p[:,0])
    return 0.5 + s*(p[:,1]-0.5) + c*(p[:,2]-0.5)

def y1_np(p):
    return p[:,0]+0.

def y2_np(p):
    c = np.cos(kappa*p[:,0])
    s = np.sin(kappa*p[:,0])
    return 0.5 + c*(p[:,1]-0.5) + s*(p[:,2]-0.5)

def y3_np(p):
    c = np.cos(kappa*p[:,0])
    s = np.sin(kappa*p[:,0])
    return 0.5 - s*(p[:,1]-0.5) + c*(p[:,2]-0.5)

def y1_d1_np(p):
    return np.ones_like(p[:,0])
def y1_d2_np(p):
    return np.zeros_like(p[:,0])

def y2_d1_np(p):
    return kappa*(y3_np(p)-0.5)
def y2_d2_np(p):
    return np.cos(kappa*p[:,0])
def y2_d3_np(p):
    return np.sin(kappa*p[:,0])

def y3_d1_np(p):
    return -kappa*(y2_np(p)-0.5)
def y3_d2_np(p):
    return -np.sin(kappa*p[:,0])
def y3_d3_np(p):
    return np.cos(kappa*p[:,0])

def y1_d1d1_np(p):
    return np.zeros_like(p[:,0])
def y1_d2d2_np(p):
    return np.zeros_like(p[:,0])

def y2_d1d1_np(p):
    return -kappa**2*(y2_np(p)-0.5)
def y2_d2d2_np(p):
    return np.zeros_like(p[:,0])

def y3_d1d1_np(p):
    return -kappa**2*(y3_np(p)-0.5)
def y3_d2d2_np(p):
    return np.zeros_like(p[:,0])

def gb_np(p):
    return (np.abs(p[:,0]-bnds[0][0])<1e-14) | (np.abs(p[:,0]-bnds[1][0])<1e-14) |\
           (np.abs(p[:,1]-bnds[0][1])<1e-14) | (np.abs(p[:,1]-bnds[1][1])<1e-14) |\
           (np.abs(p[:,2]-bnds[0][2])<1e-14) | (np.abs(p[:,2]-bnds[1][2])<1e-14)


####################################
#           JAX VERSION
####################################

def z1_jnp(p):
    return p[...,0]+0.

def z2_jnp(p):
    c = jnp.cos(kappa*p[...,0])
    s = jnp.sin(kappa*p[...,0])
    return 0.5 + c*(p[...,1]-0.5) - s*(p[...,2]-0.5)

def z3_jnp(p):
    c = jnp.cos(kappa*p[...,0])
    s = jnp.sin(kappa*p[...,0])
    return 0.5 + s*(p[...,1]-0.5) + c*(p[...,2]-0.5)

def y1_jnp(p):
    return p[...,0]+0.

def y2_jnp(p):
    c = jnp.cos(kappa*p[...,0])
    s = jnp.sin(kappa*p[...,0])
    return 0.5 + c*(p[...,1]-0.5) + s*(p[...,2]-0.5)

def y3_jnp(p):
    c = jnp.cos(kappa*p[...,0])
    s = jnp.sin(kappa*p[...,0])
    return 0.5 - s*(p[...,1]-0.5) + c*(p[...,2]-0.5)

def y1_d1_jnp(p):
    return jnp.ones_like(p[...,0])
def y1_d2_jnp(p):
    return jnp.zeros_like(p[...,0])

def y2_d1_jnp(p):
    return kappa*(y3_jnp(p)-0.5)
def y2_d2_jnp(p):
    return jnp.cos(kappa*p[...,0])
def y2_d3_jnp(p):
    return jnp.sin(kappa*p[...,0])

def y3_d1_jnp(p):
    return -kappa*(y2_jnp(p)-0.5)
def y3_d2_jnp(p):
    return -jnp.sin(kappa*p[...,0])
def y3_d3_jnp(p):
    return jnp.cos(kappa*p[...,0])

def y1_d1d1_jnp(p):
    return jnp.zeros_like(p[...,0])
def y1_d2d2_jnp(p):
    return jnp.zeros_like(p[...,0])

def y2_d1d1_jnp(p):
    return -kappa**2*(y2_jnp(p)-0.5)
def y2_d2d2_jnp(p):
    return jnp.zeros_like(p[...,0])

def y3_d1d1_jnp(p):
    return -kappa**2*(y3_jnp(p)-0.5)
def y3_d2d2_jnp(p):
    return jnp.zeros_like(p[...,0])

def gb_jnp(p):
    return (jnp.abs(p[...,0]-bnds[0][0])<1e-14) | (jnp.abs(p[...,0]-bnds[1][0])<1e-14) |\
           (jnp.abs(p[...,1]-bnds[0][1])<1e-14) | (jnp.abs(p[...,1]-bnds[1][1])<1e-14) |\
           (jnp.abs(p[...,2]-bnds[0][2])<1e-14) | (jnp.abs(p[...,2]-bnds[1][2])<1e-14)


####################################
#           TORCH VERSION
####################################

def z1_torch(p):
    return p[:,0]+0.

def z2_torch(p):
    c = torch.cos(kappa*p[:,0])
    s = torch.sin(kappa*p[:,0])
    return 0.5 + c*(p[:,1]-0.5) - s*(p[:,2]-0.5)

def z3_torch(p):
    c = torch.cos(kappa*p[:,0])
    s = torch.sin(kappa*p[:,0])
    return 0.5 + s*(p[:,1]-0.5) + c*(p[:,2]-0.5)

def y1_torch(p):
    return p[:,0]+0.

def y2_torch(p):
    c = torch.cos(kappa*p[:,0])
    s = torch.sin(kappa*p[:,0])
    return 0.5 + c*(p[:,1]-0.5) + s*(p[:,2]-0.5)

def y3_torch(p):
    c = torch.cos(kappa*p[:,0])
    s = torch.sin(kappa*p[:,0])
    return 0.5 - s*(p[:,1]-0.5) + c*(p[:,2]-0.5)

def y1_d1_torch(p):
    return torch.ones_like(p[:,0])
def y1_d2_torch(p):
    return torch.zeros_like(p[:,0])

def y2_d1_torch(p):
    return kappa*(y3_torch(p)-0.5)
def y2_d2_torch(p):
    return torch.cos(kappa*p[:,0])
def y2_d3_torch(p):
    return torch.sin(kappa*p[:,0])

def y3_d1_torch(p):
    return -kappa*(y2_torch(p)-0.5)
def y3_d2_torch(p):
    return -torch.sin(kappa*p[:,0])
def y3_d3_torch(p):
    return torch.cos(kappa*p[:,0])

def y1_d1d1_torch(p):
    return torch.zeros_like(p[:,0])
def y1_d2d2_torch(p):
    return torch.zeros_like(p[:,0])

def y2_d1d1_torch(p):
    return -kappa**2*(y2_torch(p)-0.5)
def y2_d2d2_torch(p):
    return torch.zeros_like(p[:,0])

def y3_d1d1_torch(p):
    return -kappa**2*(y3_torch(p)-0.5)
def y3_d2d2_torch(p):
    return torch.zeros_like(p[:,0])


####################################
#           OVERALL
####################################

def _dispatch(f_jnp, f_torch, f_np):
    def f(p, jax_avail=True, torch_avail=False):
        if jax_avail:
            return f_jnp(p)
        elif torch_avail:
            return f_torch(p)
        else:
            return f_np(p)
    return f

z1      = _dispatch(z1_jnp, z1_torch, z1_np)
z2      = _dispatch(z2_jnp, z2_torch, z2_np)
z3      = _dispatch(z3_jnp, z3_torch, z3_np)
y1      = _dispatch(y1_jnp, y1_torch, y1_np)
y2      = _dispatch(y2_jnp, y2_torch, y2_np)
y3      = _dispatch(y3_jnp, y3_torch, y3_np)
y1_d1   = _dispatch(y1_d1_jnp, y1_d1_torch, y1_d1_np)
y1_d2   = _dispatch(y1_d2_jnp, y1_d2_torch, y1_d2_np)
y2_d1   = _dispatch(y2_d1_jnp, y2_d1_torch, y2_d1_np)
y2_d2   = _dispatch(y2_d2_jnp, y2_d2_torch, y2_d2_np)
y2_d3   = _dispatch(y2_d3_jnp, y2_d3_torch, y2_d3_np)
y3_d1   = _dispatch(y3_d1_jnp, y3_d1_torch, y3_d1_np)
y3_d2   = _dispatch(y3_d2_jnp, y3_d2_torch, y3_d2_np)
y3_d3   = _dispatch(y3_d3_jnp, y3_d3_torch, y3_d3_np)
y1_d1d1 = _dispatch(y1_d1d1_jnp, y1_d1d1_torch, y1_d1d1_np)
y1_d2d2 = _dispatch(y1_d2d2_jnp, y1_d2d2_torch, y1_d2d2_np)
y2_d1d1 = _dispatch(y2_d1d1_jnp, y2_d1d1_torch, y2_d1d1_np)
y2_d2d2 = _dispatch(y2_d2d2_jnp, y2_d2d2_torch, y2_d2d2_np)
y3_d1d1 = _dispatch(y3_d1d1_jnp, y3_d1d1_torch, y3_d1d1_np)
y3_d2d2 = _dispatch(y3_d2d2_jnp, y3_d2d2_torch, y3_d2d2_np)

def gb(p,jax_avail = True,torch_avail = False):
    if jax_avail:
        return gb_jnp(p)
    elif torch_avail:
        return gb_np(p)
    else:
        return gb_np(p)

def box_geom(jax_avail=True,torch_avail = False):
    if jax_avail:
        return jnp.array(bnds)
    elif torch_avail:
        return np.array(bnds)
    else:
        return np.array(bnds)
def bounds():
    return bnds


def param_geom(jax_avail = True,torch_avail=False, hpsalt=False):
    Geom = ParametrizedGeometry3Dalt if hpsalt else ParametrizedGeometry3D
    return Geom(
                box_geom(jax_avail,torch_avail),\
                z1=lambda p:z1(p,jax_avail,torch_avail),z2=lambda p:z2(p,jax_avail,torch_avail),z3=lambda p:z3(p,jax_avail,torch_avail),\
                y1=lambda p:y1(p,jax_avail,torch_avail),y2=lambda p:y2(p,jax_avail,torch_avail),y3=lambda p:y3(p,jax_avail,torch_avail),\
                y1_d1=lambda p:y1_d1(p,jax_avail,torch_avail), y1_d2=lambda p:y1_d2(p,jax_avail,torch_avail),\
                y2_d1=lambda p:y2_d1(p,jax_avail,torch_avail), y2_d2=lambda p:y2_d2(p,jax_avail,torch_avail),y2_d3=lambda p:y2_d3(p,jax_avail,torch_avail),\
                y3_d1=lambda p:y3_d1(p,jax_avail,torch_avail), y3_d2=lambda p:y3_d2(p,jax_avail,torch_avail),y3_d3=lambda p:y3_d3(p,jax_avail,torch_avail),\
                y1_d1d1=lambda p:y1_d1d1(p,jax_avail,torch_avail), y1_d2d2=lambda p:y1_d2d2(p,jax_avail,torch_avail),\
                y2_d1d1=lambda p:y2_d1d1(p,jax_avail,torch_avail), y2_d2d2=lambda p:y2_d2d2(p,jax_avail,torch_avail),\
                y3_d1d1=lambda p:y3_d1d1(p,jax_avail,torch_avail), y3_d2d2=lambda p:y3_d2d2(p,jax_avail,torch_avail)
                )

####################################
#       slab functions
####################################


def slabs(N):
    slabs = []
    H = (bnds[1][0]-bnds[0][0])/N
    for n in range(N):
        bnds_n = [[bnds[0][0]+n*H,bnds[0][1],bnds[0][2]],[bnds[0][0]+(n+1)*H,bnds[1][1],bnds[1][2]]]
        slabs+=[bnds_n]
    return slabs,H
def connectivity(slabs):
    N=len(slabs)
    connectivity = []
    for i in range(N-1):
        connectivity+=[[i,i+1]]
    if_connectivity = []
    for i in range(N-1):
        if_connectivity+=[[i-1 if i>0 else -1, i+1 if i<N-2 else -1]]
    return connectivity,if_connectivity

# N is number of single slabs!!!
# convention: ith dSlab is the double slab that has the (i+1)th interface as its central interface
# (non-periodic: N-1 interior interfaces, -1 = no neighbour)

def dSlabs(N):
    dSlabs = []
    H = (bnds[1][0]-bnds[0][0])/N
    connectivity=[]
    for n in range(N-1):
        c = bnds[0][0]+(n+1)*H
        bnds_n = [[c-H,bnds[0][1],bnds[0][2]],[c+H,bnds[1][1],bnds[1][2]]]
        if n == 0:
            connectivity+=[[-1,1]]
        elif n == N-2:
            connectivity+=[[n-1,-1]]
        else:
            connectivity+=[[n-1,n+1]]
        dSlabs+=[bnds_n]
    return dSlabs,connectivity,H


####################################
#       validate diff
####################################


def check_param():
    p = np.random.uniform(size=(100,3))*np.array([L,1.,1.])
    z = np.stack([z1(p,False),z2(p,False),z3(p,False)],axis=1)
    y = np.stack([y1(z,False),y2(z,False),y3(z,False)],axis=1)
    print("err y =",np.linalg.norm(p-y,ord=np.inf))

    Y   = [y1,y2,y3]
    dY  = [[y1_d1,y1_d2,None],[y2_d1,y2_d2,y2_d3],[y3_d1,y3_d2,y3_d3]]
    ddY = [[y1_d1d1,y1_d2d2,None],[y2_d1d1,y2_d2d2,None],[y3_d1d1,y3_d2d2,None]]
    zero = lambda q,j=False: np.zeros_like(q[:,0])
    h = 1e-4
    err1 = 0.; err2 = 0.
    for i in range(3):
        for j in range(3):
            e = np.zeros(3); e[j] = h
            fp = Y[i](z+e,False); fm = Y[i](z-e,False); f0 = Y[i](z,False)
            d  = (dY[i][j]  or zero)(z,False)
            dd = (ddY[i][j] or zero)(z,False)
            err1 = max(err1,np.max(np.abs((fp-fm)/(2*h)-d)))
            err2 = max(err2,np.max(np.abs((fp-2*f0+fm)/h**2-dd)))
    print("err dy =",err1,"  err ddy =",err2)
