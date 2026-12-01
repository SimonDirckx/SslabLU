"""
Check that SOMS (2D, Gauss-Legendre interfaces) and HPS (hpsmultidomain, torch,
Chebyshev interfaces: no mixed term, so interpolate=False) use matching
discretizations, from the objects they actually build (not from formulas):

  (1) interfaces: p nodes per box edge in both methods -- SOMS at the Gauss-Legendre
      points (numpy's leggauss mapped to each edge), HPS at the p interior nodes of
      the (p+2)-point Chebyshev grid of the edge, which are exactly the interior
      nodes of the SOMS domino grid in its short direction;
  (2) HPS leaves: (p+2) x (p+2) Chebyshev (with endpoints) nodes;
  (3) SOMS dominoes: (p+2) x [p_fac (p+2)] Chebyshev nodes, [.] = round to the
      nearest odd integer, with the interface on a grid line;
  (4) the volume grids used for the volume errors coincide.

    python test/rkprop/checkDofsSOMSvsHPS.py [--p 6 10 12] [--nbx 4 --nby 3] [--pfac 1.41421356 1.2]
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import torch
import solver.SOMS.SOMS2D_csr as soms2d
from solver.hpsmultidomain.hpsmultidomain.domain_driver import Domain_Driver
from solver.hpsmultidomain.hpsmultidomain.geom import BoxGeometry
import solver.hpsmultidomain.hpsmultidomain.pdo as hps_pdo

torch.set_default_dtype(torch.double)

ap = argparse.ArgumentParser()
ap.add_argument("--p", type=int, nargs="+", default=[6, 10, 12])
ap.add_argument("--nbx", type=int, default=4)
ap.add_argument("--nby", type=int, default=3)
ap.add_argument("--Lx", type=float, default=1.0)
ap.add_argument("--Ly", type=float, default=0.75)
ap.add_argument("--pfac", type=float, nargs="+", default=[np.sqrt(2.0), 1.2])
args = ap.parse_args()

TOL = 1e-12
nfail = 0


def check(cond, msg):
    global nfail
    print(("  ok   " if cond else "  FAIL ") + msg)
    nfail += 0 if cond else 1


def round_odd(x):
    """nearest odd integer (independent of SOMS2D_csr.cheb_counts)"""
    lo = 2 * np.floor((x - 1) / 2) + 1
    return int(lo if x - lo <= lo + 2 - x else lo + 2)


def gl(p, a, b):
    t = np.polynomial.legendre.leggauss(p)[0]
    return np.sort(a + (b - a) * (t + 1) / 2)


def cheb(n, a, b):
    return np.sort(a + (b - a) * (1 - np.cos(np.pi * np.arange(n) / (n - 1))) / 2)


def uniq(v):
    """distinct values (grouped by rounding, returned UNrounded), sorted"""
    v = np.asarray(v)
    _, idx = np.unique(np.round(v, 9), return_index=True)
    return np.sort(v[idx])


def edge_nodes(XY, nbx, nby, hx, hy):
    """Group skeleton points by box edge -> {('v'|'h', i, j): sorted coords along the edge}."""
    out = {}
    for x, y in XY:
        fx, fy = x / hx, y / hy
        if abs(fx - round(fx)) < 1e-9:          # on a vertical edge
            key = ('v', int(round(fx)), int(np.floor(fy)))
            out.setdefault(key, []).append(y)
        elif abs(fy - round(fy)) < 1e-9:        # on a horizontal edge
            key = ('h', int(np.floor(fx)), int(round(fy)))
            out.setdefault(key, []).append(x)
        else:
            out.setdefault(('none',), []).append((x, y))
    return {k: np.sort(v) if k != ('none',) else v for k, v in out.items()}


def cheb_int(p, a, b):
    """the p interior nodes of the (p+2)-point Chebyshev-with-endpoints grid of [a, b]"""
    return cheb(p + 2, a, b)[1:-1]


def check_edges(name, XY, p, nbx, nby, hx, hy, interior_only, nodes=gl):
    E = edge_nodes(XY, nbx, nby, hx, hy)
    check(('none',) not in E, f"{name}: every skeleton node lies on a box edge")
    E.pop(('none',), None)
    nv = (nbx - 1 if interior_only else nbx + 1) * nby
    nh = nbx * (nby - 1 if interior_only else nby + 1)
    check(len(E) == nv + nh, f"{name}: {len(E)} edges carry nodes (expected {nv + nh})")
    counts = sorted({len(v) for v in E.values()})
    check(counts == [p], f"{name}: nodes per edge = {counts} (expected [{p}])")
    err = 0.
    for (kind, i, j), v in E.items():
        ref = nodes(p, j * hy, (j + 1) * hy) if kind == 'v' else nodes(p, i * hx, (i + 1) * hx)
        err = max(err, np.max(np.abs(v - ref)))
    what = "Gauss-Legendre" if nodes is gl else "interior Chebyshev of the (p+2)-point grid"
    check(err < TOL, f"{name}: nodes = {what} on each edge (max dev {err:.1e})")
    return E


for p in args.p:
    nbx, nby, Lx, Ly = args.nbx, args.nby, args.Lx, args.Ly
    hx, hy = Lx / nbx, Ly / nby
    print(f"\n===== p = {p}, {nbx} x {nby} boxes on [0,{Lx}] x [0,{Ly}] (hx = {hx:g}, hy = {hy:g})")

    # ------------------------------------------------------------------ HPS
    pdo = hps_pdo.PDO_2d(c11=hps_pdo.const(1.), c22=hps_pdo.const(1.), c=hps_pdo.const(-4.))
    H = Domain_Driver(BoxGeometry(torch.tensor([[0., 0.], [Lx, Ly]])), pdo, 2.,
                      np.array([hx / 2, hy / 2]), p=p + 2, d=2)
    H.build(sparse_assembly='reduced_cpu', solver_type='MUMPS', verbose=False)
    print("HPS")
    check(not H.hps.interpolate, "HPS: Chebyshev interface path active (interpolate=False)")
    check(list(np.atleast_1d(H.hps.q)) == [p, p], f"HPS: q = {list(np.atleast_1d(H.hps.q))} (expected [{p}, {p}])")
    XY_hi = H.hps.xx_ext[H.hps.I_copy1].numpy()
    XY_all = H.XX_active.numpy()
    E_hps = check_edges("HPS interior skeleton (rows of Aii)", XY_hi, p, nbx, nby, hx, hy, True, cheb_int)
    check_edges("HPS full skeleton", XY_all, p, nbx, nby, hx, hy, False, cheb_int)
    check(H.A_CC.shape == (len(XY_hi), len(XY_hi)), f"HPS: Aii is {H.A_CC.shape}")
    G = H.hps.grid_xx.numpy()                                  # (nboxes, npts, 2)
    check(G.shape[0] == nbx * nby and G.shape[1] == (p + 2) ** 2,
          f"HPS: {G.shape[0]} leaves x {G.shape[1]} points (expected {nbx*nby} x {(p+2)**2})")
    devs, cnts = 0., set()
    for b in range(G.shape[0]):
        ux, uy = uniq(G[b, :, 0]), uniq(G[b, :, 1])
        cnts.add((len(ux), len(uy)))
        i, j = int(np.floor(ux[0] / hx + 0.5)), int(np.floor(uy[0] / hy + 0.5))
        if len(ux) == p + 2 and len(uy) == p + 2:
            devs = max(devs, np.max(np.abs(ux - cheb(p + 2, i * hx, (i + 1) * hx))),
                       np.max(np.abs(uy - cheb(p + 2, j * hy, (j + 1) * hy))))
    check(cnts == {(p + 2, p + 2)}, f"HPS: leaf grid = {sorted(cnts)} distinct (x, y) (expected ({p+2}, {p+2}))")
    check(devs < TOL, f"HPS: leaf grid = Chebyshev with endpoints (max dev {devs:.1e})")

    # ----------------------------------------------------------------- SOMS
    for pf in args.pfac:
        print(f"SOMS, p_fac = {pf:.6g}:  expected domino grid {p + 2} x {round_odd(pf * (p + 2))}"
              f"  ([{pf * (p + 2):.3f}] -> {round_odd(pf * (p + 2))})")
        Sii, Sib, _, XY, Ii, Ib = soms2d.SOMS_solver_sparse(p, p, nbx, nby, Lx, Ly,
                                                            {'c11': 1., 'c22': 1., 'c': 4.}, p_factor=pf)
        check_edges("SOMS interior skeleton (rows of Sii)", XY[Ii], p, nbx, nby, hx, hy, True)
        check_edges("SOMS full skeleton", XY, p, nbx, nby, hx, hy, False)
        check(Sii.shape == (len(Ii), len(Ii)) and Sib.shape == (len(Ii), len(Ib)),
              f"SOMS: Sii {Sii.shape}, Sib {Sib.shape}")
        nl = round_odd(pf * (p + 2))
        for d in (0, 1):
            loc = soms2d.precompute_local(d, p, p, hx, hy, True, pf)
            ux, uy = uniq(loc['X']), uniq(loc['Y'])
            want = (nl, p + 2) if d == 0 else (p + 2, nl)
            check((len(ux), len(uy)) == want,
                  f"SOMS dir {d}: domino grid {len(ux)} x {len(uy)} (expected {want[0]} x {want[1]})")
            if (len(ux), len(uy)) == want:
                rx = cheb(want[0], 0, 2 * hx if d == 0 else hx)
                ry = cheb(want[1], 0, hy if d == 0 else 2 * hy)
                dev = max(np.max(np.abs(ux - rx)), np.max(np.abs(uy - ry)))
                check(dev < TOL, f"SOMS dir {d}: domino grid = Chebyshev with endpoints (max dev {dev:.1e})")
            c = (ux if d == 0 else uy)
            h = hx if d == 0 else hy
            check(np.any(np.abs(c - h) < TOL), f"SOMS dir {d}: interface x_{d} = h is a grid line")
            # HPS interface nodes = interior nodes of the SOMS domino short-direction grid
            short = (uy if d == 0 else ux)[1:-1]
            kind, step = ('v', hy) if d == 0 else ('h', hx)
            dev = max(np.max(np.abs((v - (k[2] if kind == 'v' else k[1]) * step) - short))
                      for k, v in E_hps.items() if k[0] == kind and len(v) == len(short))
            nmatch = sum(1 for k, v in E_hps.items() if k[0] == kind and len(v) == len(short))
            nkind = sum(1 for k in E_hps if k[0] == kind)
            check(nmatch == nkind and dev < TOL,
                  f"SOMS dir {d}: HPS {'vertical' if d == 0 else 'horizontal'} edge nodes = interior "
                  f"nodes of the domino short-direction grid ({nmatch}/{nkind} edges, max dev {dev:.1e})")
            check(loc['B'].shape == (len(loc['X']), 6 * p) and loc['P'].shape == (p, p + 2),
                  f"SOMS dir {d}: lift E^+ {loc['B'].shape} (N x 6p), I_c {loc['P'].shape} (p x p+2)")
        # volume grids (box reconstruction) vs HPS leaf grids
        u0 = np.zeros(XY.shape[0])
        XV, _ = soms2d.box_solutions(p, p, nbx, nby, u0, Lx, Ly)
        same = np.array_equal(uniq_rows := np.unique(np.round(XV, 11), axis=0),
                              np.unique(np.round(G.reshape(-1, 2), 11), axis=0))
        check(same and XV.shape[0] == G.shape[0] * G.shape[1],
              f"SOMS volume grid ({XV.shape[0]} pts) = HPS leaf grids ({G.shape[0]*G.shape[1]} pts)")

    # same number of interior skeleton DOFs (points differ: Gauss-Legendre vs Chebyshev)
    check(len(Ii) == len(XY_hi),
          f"SOMS and HPS have the same number of interior skeleton DOFs ({len(Ii)} vs {len(XY_hi)})")

print("\n" + ("ALL CHECKS PASSED" if nfail == 0 else f"{nfail} CHECK(S) FAILED"))
sys.exit(1 if nfail else 0)
