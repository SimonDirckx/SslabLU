"""
Round-trip test of the twisted-beam parametrization (geometry/geom_3D/twistedBeam.py).

Reference points p in [0,L] x [0,1] x [0,1] are mapped forward, z = Phi(p)
(z1, z2, z3), and back, y = Phi^{-1}(z) (y1, y2, y3).  Reported per backend
(numpy, torch, jax) and per (L, nrot): max_i ||p_i - y_i||_inf.

Points: uniform random points plus a tensor grid that includes the end caps
x = 0, L and the side faces u, v in {0, 1}.

    python test/direct-solve/twistedBeamParamTest.py [--npts 100000] [--tol 1e-12]
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import torch
import jax
jax.config.update("jax_enable_x64", True)   # jax defaults to float32
import jax.numpy as jnp

import geometry.geom_3D.twistedBeam as beam

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--npts", type=int, default=100000, help="random reference points (default 100000)")
parser.add_argument("--ngrid", type=int, default=21, help="grid points per direction (default 21)")
parser.add_argument("--tol", type=float, default=1e-12,
                    help="pass if max error <= tol * max(1, L) (default 1e-12)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

cases = [(10., 5), (10., 1), (1., 1), (2.5, 3)]       # (L, nrot)


def points(L):
    rng = np.random.default_rng(args.seed)
    P = rng.uniform(size=(args.npts, 3))*np.array([L, 1., 1.])
    g = [np.linspace(0., L, args.ngrid), np.linspace(0., 1., args.ngrid), np.linspace(0., 1., args.ngrid)]
    G = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.vstack([P, G])


def round_trip(P, backend):
    if backend == "numpy":
        p, kw, back = P, dict(jax_avail=False, torch_avail=False), np.asarray
        stack = np.stack
    elif backend == "torch":
        p, kw, back = torch.from_numpy(P), dict(jax_avail=False, torch_avail=True), lambda t: t.numpy()
        stack = torch.stack
    else:  # jax
        p, kw, back = jnp.asarray(P), dict(jax_avail=True, torch_avail=False), np.asarray
        stack = jnp.stack
    z = stack([beam.z1(p, **kw), beam.z2(p, **kw), beam.z3(p, **kw)], 1)
    y = stack([beam.y1(z, **kw), beam.y2(z, **kw), beam.y3(z, **kw)], 1)
    return back(z), back(y)


ok = True
print(f"{'L':>6} {'nrot':>5} {'backend':>8} {'npts':>9}  {'max |p - y|':>12}  {'max |z_np - z|':>14}  result")
for L, nrot in cases:
    beam.set_params(L, nrot)
    P = points(L)
    z_ref = None
    for backend in ("numpy", "torch", "jax"):
        z, y = round_trip(P, backend)
        assert y.dtype == np.float64, f"{backend}: {y.dtype}"
        err = np.max(np.abs(P - y))
        if z_ref is None:
            z_ref = z
        dz = np.max(np.abs(z - z_ref))          # backends agree on the forward map
        passed = err <= args.tol*max(1., L) and dz <= args.tol*max(1., L)
        ok &= passed
        print(f"{L:6g} {nrot:5d} {backend:>8} {len(P):9d}  {err:12.3e}  {dz:14.3e}  {'PASS' if passed else 'FAIL'}")

beam.set_params()   # restore defaults (L = 10, nrot = 5)
print("\nOVERALL:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
