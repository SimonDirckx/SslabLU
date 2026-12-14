"""
Field plot of the twisted-beam OMS solution: u on the planes y = .5, z = .5
(volume solution, evaluated with multislab.interpHPSSlabs) and the interface
closest to x = L/2 (interface solution on its own nodes).  Shared by twistedBeamTest.py and
twistedBeamInterpTest.py.

Plot the cuts saved by twistedBeamTest.py --output_cuts (no solve):
    python twistedBeamPlot.py twistedBeam_cuts_<set-up>.npz [--fname PNG]
"""
import argparse
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from mpl_toolkits.mplot3d import proj3d
from matplotlib.transforms import Bbox
from scipy.interpolate import barycentric_interpolate
from scipy.linalg import block_diag
from scipy.ndimage import distance_transform_edt

import geometry.geom_3D.twistedBeam as beam

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PPW = 10                                # plane samples per wavelength
ELEV, AZIM = 25, -40                    # view angles of the plots
CUTS = ('y', 'z', 'interface')          # y = .5, z = .5, interface closest to x = L/2


def eval_volume(OMS, uhat, pts, device='cpu', dbg=0):
    """Volume solution at reference points pts (n,3): only a covering subset
    of the double slabs is solved, and only in the leaf boxes holding points.
    The leaf solves run on `device` (CPU by default, whatever device the OMS
    solve used)."""
    import multislab.interpHPSSlabs as interpHPSSlabs
    return interpHPSSlabs.interp(OMS, uhat, pts, device=device, dbg=dbg)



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


def beam_xs(n, x0=0., x1=None):
    """n equispaced x in [x0, x1] (default [0, L]) plus the kinks of
    half_width (rotation angle kappa*x = pi/4 mod pi/2) inside."""
    x1 = beam.L if x1 is None else x1
    xs = np.linspace(x0, x1, n)
    if beam.kappa != 0:
        ka, kb = sorted((beam.kappa*x0, beam.kappa*x1))
        k = np.arange(np.ceil((ka-np.pi/4)/(np.pi/2)), np.floor((kb-np.pi/4)/(np.pi/2))+1)
        xs = np.union1d(xs, (np.pi/4 + k*np.pi/2)/beam.kappa)
    return xs


def half_width(xs):
    """Half-width of the cuts y = .5 and z = .5 at x: the beam cross-section is
    the unit square rotated by kappa*x about (.5, .5), so a line through the
    axis meets it at distance .5/max(|cos|, |sin|) of that angle."""
    th = beam.kappa*np.asarray(xs)
    return .5/np.maximum(np.abs(np.cos(th)), np.abs(np.sin(th)))


def _strip(A, B, C, D, n):
    """n quads subdividing the planar quad A-B-C-D along A->B (and D->C)."""
    s = np.linspace(0., 1., n+1)[:, None]
    P, Q = A+s*(B-A), D+s*(C-D)
    return np.stack([P[:-1], P[1:], Q[1:], Q[:-1]], axis=1)


def outline_ribbons(xs, x_if, w, n_sub=16):
    """
    The outlines of the three cuts as thin ribbons (quads, width w) lying in
    the cut planes just outside the cuts, so they can be depth sorted with the
    plane quads: two side ribbons and two end ribbons for each of y = .5 and
    z = .5 (on the x samples xs of the planes), and a square ring at x = x_if.
    """
    h = half_width(xs)
    R = []
    for d in (2, 1):                         # y = .5 (varies z), z = .5 (varies y)
        def P(x, t):
            p = np.full(np.broadcast(x, t).shape + (3,), .5)
            p[..., 0] = x; p[..., d] += t
            return p
        for sgn in (-1., 1.):
            a, b = P(xs, sgn*h), P(xs, sgn*(h+w))
            R.append(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
        for x, out in ((xs[0], -w), (xs[-1], w)):
            hh = half_width(x)+w
            R.append(_strip(P(x, -hh), P(x, hh), P(x+out, hh), P(x+out, -hh), n_sub))
    sq = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=float)
    out = .5 + (sq-.5)*(1+2*w)               # square offset outward by w (in-plane)
    for k in range(4):
        q = [np.r_[x_if, v] for v in (sq[k], sq[(k+1)%4], out[(k+1)%4], out[k])]
        R.append(to_phys(_strip(*q, n_sub).reshape(-1, 3)).reshape(-1, 4, 3))
    return np.concatenate(R)


def _tensor_order(pc):
    """Ordering of interface nodes pc (n,3) as a tensor grid in (y, z), and its
    shape: pc[o].reshape(ny, nz, 3)."""
    o = np.lexsort((pc[:,2], np.round(pc[:,1], 12)))
    ny = len(np.unique(np.round(pc[:,1], 12))); nz = len(pc)//ny
    assert ny*nz == len(pc), "interface nodes are not a tensor grid"
    return o, ny, nz


def interface_values(OMS, uhat):
    """
    The interface solution on its own collocation nodes, all interfaces:
    dict with the reference coordinates if_x (n_dslabs,), if_y (ny,), if_z (nz,)
    of the nodes (the same tensor grid on every interface) and the values
    if_u (n_dslabs, ny, nz).
    """
    uhat = np.asarray(uhat)
    X, U = [], []
    for info, dofs in zip(OMS._slab_info, OMS.glob_target_dofs):
        pc = np.asarray(info.pts_c)
        o, ny, nz = _tensor_order(pc)
        P = pc[o].reshape(ny, nz, 3)
        if not U:
            y, z = P[:, 0, 1], P[0, :, 2]
        G = np.stack(np.meshgrid(y, z, indexing='ij'), -1)
        assert P.shape[:2] == G.shape[:2] and np.allclose(P[..., 1:], G, atol=1e-10), \
            "interfaces do not share one tensor grid"
        X.append(P[0, 0, 0])
        U.append(uhat[np.asarray(dofs)][o].reshape(ny, nz))
    return dict(if_x=np.array(X), if_y=y, if_z=z, if_u=np.stack(U))


def eval_cuts(OMS, uhat, kh, H, ppw=PPW, device='cpu', dbg=0):
    """
    u on the three cuts of plot_field, in the order of CUTS: the planes y = .5
    and z = .5 (grids set by the beam, kh and ppw only) and the interface
    closest to x = L/2 (its own nodes, so set by the slab set-up).
    Returns a dict: ref / phys (reference / physical points) and u, lists of
    (m,n,3) / (m,n) arrays; xs, the x samples of the planes; x_if, the position
    of the interface.
    """
    import multislab.oms as oms
    r = np.sqrt(.5)                          # half-diagonal of the cross-section
    lam = 2*np.pi/kh
    # boundary-fitted grids on y = .5 and z = .5: t from -h(x) to h(x)
    xs = beam_xs(int(np.ceil(beam.L/lam*ppw))+1)
    S = np.linspace(-1., 1., int(np.ceil(2*r/lam*ppw))+1)
    X = np.repeat(xs[:, None], len(S), axis=1)
    T = .5 + half_width(xs)[:, None]*S[None, :]
    C = np.full_like(X, .5)
    planes = [np.stack([X, C, T], -1), np.stack([X, T, C], -1)]   # y = .5, z = .5

    # physical -> reference (clipped onto the beam against rounding), one pass
    refs = []
    for Q in planes:
        q = Q.reshape(-1,3)
        ref = np.stack([beam.y1(q,False), beam.y2(q,False), beam.y3(q,False)], -1)
        ref[:, 1:] = np.clip(ref[:, 1:], 0., 1.)
        refs.append(ref.reshape(Q.shape))
    vals = eval_volume(OMS, uhat, np.concatenate([ref.reshape(-1, 3) for ref in refs]), device=device, dbg=dbg)
    Us, k = [], 0
    for Q in planes:
        m = Q.shape[0]*Q.shape[1]
        Us.append(vals[k:k+m].reshape(Q.shape[:2])); k += m

    # interface closest to x = L/2 (interface j at x = (j+1) H; with N odd two
    # are equally close and either may be taken), on its tensor grid of nodes
    x_if = (np.arange(len(OMS.slabList))+1)*H
    j = int(np.argmin(np.abs(x_if-beam.L/2)))
    pc = OMS._slab_info[j].pts_c
    uc = np.asarray(uhat)[oms._as_index(OMS.glob_target_dofs[j])]
    o, nu, nv = _tensor_order(pc)
    # add the boundary of the cross-section, with the Dirichlet data
    Pc = pc[o].reshape(nu, nv, 3)
    uv = [np.r_[0., Pc[:, 0, 1], 1.], np.r_[0., Pc[0, :, 2], 1.]]
    G = np.stack(np.meshgrid(np.full(1, pc[0, 0]), *uv, indexing='ij'), -1)[0]
    Ug = np.empty(G.shape[:2], dtype=np.result_type(uc.dtype, np.float64))
    Ug[1:-1, 1:-1] = uc[o].reshape(nu, nv)
    rim = np.ones(G.shape[:2], dtype=bool); rim[1:-1, 1:-1] = False
    Ug[rim] = np.asarray(OMS._rhs_cache.bc(G[rim])).reshape(-1)
    refs.append(G); planes.append(to_phys(G.reshape(-1, 3)).reshape(G.shape)); Us.append(Ug)
    return dict(xs=xs, x_if=x_if[j], ref=refs, phys=planes, u=Us)


def cuts_setup(kh, p, hps_boxes, n_dslabs, ppw=PPW):
    """Identifiers of a run, stored with the cuts. hps_boxes: leaf boxes per
    direction in one double-wide slab; n_dslabs: number of double-wide slabs."""
    return dict(kh=float(kh), L=beam.L, nrot=beam.nrot, ppw=ppw, p=int(p),
                hps_boxes=tuple(int(n) for n in hps_boxes), n_dslabs=int(n_dslabs))


def data_filename(kind, setup):
    """File name of the saved data; kind: 'cuts' or 'interfaces'."""
    return ('twistedBeam_%s_L%g_nrot%d_kh%.4f_p%d_hps%s_nds%d.npz'
            % (kind, setup['L'], setup['nrot'], setup['kh'], setup['p'],
               'x'.join(map(str, setup['hps_boxes'])), setup['n_dslabs']))


def save_cuts(cuts, setup, out_dir=OUT_DIR):
    """Write the cuts (eval_cuts) and the set-up to out_dir."""
    data = dict(setup)
    for name, ref, u in zip(CUTS, cuts['ref'], cuts['u']):
        data['pts_'+name], data['u_'+name] = ref, u
    fname = os.path.join(out_dir, data_filename('cuts', setup))
    np.savez(fname, **data)
    print("cuts saved to", fname)
    return fname


def save_interfaces(interfaces, setup, out_dir=OUT_DIR):
    """Write the interface solution (interface_values) and the set-up to out_dir."""
    fname = os.path.join(out_dir, data_filename('interfaces', setup))
    np.savez(fname, **setup, **interfaces)
    print("interface values saved to", fname)
    return fname


def load_interfaces(fname, setup):
    """
    Read the interface solution of a save_interfaces file, as reference for a run of
    the given set-up.  Raises unless the file holds the same problem (kh, beam),
    the same HPS boxes and number of double slabs, and p >= that of the run.
    """
    with np.load(fname) as f:
        if 'if_u' not in f.files:
            raise ValueError("%s has no interface values; --input needs a file "
                             "written with --output_interfaces" % fname)
        data = {k: f[k] for k in f.files if k in setup or k.startswith('if_')}
    for k in ('kh', 'L', 'nrot', 'hps_boxes', 'n_dslabs'):
        if np.shape(data[k]) != np.shape(setup[k]) or \
                not np.allclose(data[k], setup[k], rtol=1e-12, atol=0.):
            raise ValueError("%s has %s = %s, this run has %s"
                             % (fname, k, data[k].tolist(), setup[k]))
    if data['p'] < setup['p']:
        raise ValueError("%s has p = %d, lower than p = %d of this run: the input must be "
                         "the finer of the two" % (fname, data['p'], setup['p']))
    return data


def _box_interp_matrix(fine, coarse, n_box):
    """Matrix from values at the nodes `fine` to the nodes `coarse` (both
    sorted, in [0, 1]): polynomial interpolation in each of n_box equal boxes."""
    F, C = fine.reshape(n_box, -1), coarse.reshape(n_box, -1)
    edges = np.arange(n_box+1)/n_box
    for N in (F, C):
        assert np.all((N > edges[:-1, None]) & (N < edges[1:, None])), "nodes do not match the boxes"
    return block_diag(*[barycentric_interpolate(f, np.eye(len(f)), c) for f, c in zip(F, C)])


def compare_interfaces(interfaces, setup, stored):
    """
    Error of the interface solution (interface_values) against the stored one
    with p at least as high (load_interfaces): the stored values are
    interpolated to the nodes of this run, per leaf face with their own
    polynomial.  Prints and returns the relative 2-norm and inf-norm of the
    difference over the nodes of all interfaces.
    """
    if not np.allclose(interfaces['if_x'], stored['if_x']):
        raise ValueError("the stored interfaces are at other positions than those of this run")
    Ay, Az = [_box_interp_matrix(stored[k], interfaces[k], n)
              for k, n in (('if_y', setup['hps_boxes'][1]), ('if_z', setup['hps_boxes'][2]))]
    ref = Ay @ stored['if_u'] @ Az.T
    diff, ref = (interfaces['if_u']-ref).ravel(), ref.ravel()
    err2, errinf = [np.linalg.norm(diff, o)/np.linalg.norm(ref, o) for o in (2, np.inf)]
    print("interface error, p = %d vs p = %d: rel 2-norm = %.3e, rel inf-norm = %.3e"
          % (setup['p'], stored['p'], err2, errinf))
    return err2, errinf


def beam_axes():
    """Figure and 3D axes with the view and scale shared by all beam plots."""
    import matplotlib.pyplot as plt
    r = np.sqrt(.5)                          # half-diagonal of the cross-section
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')             # whole figure, cropped on saving
    ax.computed_zorder = False                                   # draw by zorder
    ax.set_axis_off()
    ax.set_xlim(0, beam.L); ax.set_ylim(.5-r, .5+r); ax.set_zlim(.5-r, .5+r)
    ax.set_box_aspect((beam.L, 2*r, 2*r), zoom=1.3)
    ax.view_init(elev=ELEV, azim=AZIM)
    return fig, ax


def beam_lines(n_sections=0):
    """Beam outline: 4 corner curves, then the cross-section squares at x = 0,
    n_sections interior positions and x = L."""
    xs = np.linspace(0., beam.L, 64*int(beam.nrot*beam.L)+1)
    sq = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]], dtype=float)  # closed unit square (u,v)
    lines = [to_phys(np.column_stack([xs, np.full_like(xs,u), np.full_like(xs,v)]))
             for u, v in sq[:4]]
    return lines + [to_phys(np.column_stack([np.full(5,x0), sq]))
                    for x0 in np.linspace(0., beam.L, n_sections+2)]


def beam_bbox(fig, ax):
    """Pixel box of the beam (corner curves + end caps)."""
    fig.canvas.draw()
    px, py, _ = proj3d.proj_transform(*np.concatenate(beam_lines()).T, ax.M)
    Pd = ax.transData.transform(np.column_stack([px, py]))
    return Bbox.from_extents(*Pd.min(axis=0), *Pd.max(axis=0))


def ink_mask(fig):
    """Visible pixels of the figure, (height, width) bool, row 0 at the bottom
    (invisible artists, such as an outline with opacity 0, do not count)."""
    buf = io.BytesIO()
    fig.savefig(buf, format='rgba', dpi=fig.dpi, transparent=True)
    W, Hf = fig.canvas.get_width_height()
    return np.frombuffer(buf.getvalue(), dtype=np.uint8).reshape(Hf, W, 4)[::-1, :, 3] > 0


def mask_bbox(A):
    """Pixel box of the True entries of an ink_mask."""
    rows, cols = np.flatnonzero(A.any(axis=1)), np.flatnonzero(A.any(axis=0))
    return Bbox.from_extents(cols[0], rows[0], cols[-1]+1, rows[-1]+1)


def place_colorbar(fig, mappable, field, length, width=14):
    """
    Horizontal colorbar (length x width pixels), numbers below it, at the top
    right of the plotted field (ink_mask `field`): flush with its right edge,
    and lowered until the distance to the field is the font size of the numbers.
    """
    W, Hf = fig.bbox.width, fig.bbox.height
    x1, y0 = mask_bbox(field).x1-length, Hf-width
    cax = fig.add_axes([x1/W, y0/Hf, length/W, width/Hf])
    fig.colorbar(mappable, cax=cax, orientation='horizontal')
    fig.canvas.draw()
    labels = [l for l in cax.get_xticklabels() if l.get_text()
              and cax.get_xlim()[0] <= l.get_position()[0] <= cax.get_xlim()[1]]
    gap = labels[0].get_fontsize()*fig.dpi/72
    renderer = fig.canvas.get_renderer()
    boxes = [cax.get_window_extent(renderer)]+[l.get_window_extent(renderer) for l in labels]
    # a number may stick out beyond the end of the bar
    dx = min(0., x1+length-max(b.x1 for b in boxes))
    # distance of every pixel to the field, on a canvas extended upward
    pad = int(Hf)
    dist = distance_transform_edt(~np.pad(field, ((0, pad), (0, 0))))
    cut = [(int(np.floor(b.y0)), int(np.ceil(b.y1)), int(np.floor(b.x0+dx)), int(np.ceil(b.x1+dx)))
           for b in boxes]
    def clear(dy):
        return all(dist[r0+dy:r1+dy, c0:c1].min() >= gap for r0, r1, c0, c1 in cut)
    dy = pad-width                           # start above everything, move down
    while min(c[0] for c in cut)+dy > 0 and clear(dy-1):
        dy -= 1
    cax.set_position([(x1+dx)/W, (y0+dy)/Hf, length/W, width/Hf])
    return cax


def axis_indicator(fig, B):
    """Small x/y/z indicator in the bottom-left corner of the beam box B."""
    W, Hf = fig.bbox.width, fig.bbox.height
    sz = 0.3*min(B.width, B.height)
    tax = fig.add_axes([(B.x0+0.06*B.width)/W, (B.y0+0.16*B.height)/Hf, sz/W, sz/Hf], projection='3d')
    tax.set_axis_off(); tax.view_init(elev=ELEV, azim=AZIM); tax.set_box_aspect((1, 1, 1))
    tax.set_xlim(0, 1); tax.set_ylim(0, 1); tax.set_zlim(0, 1)
    for d, lab in enumerate('xyz'):
        e_d = np.eye(3)[d]
        tax.quiver(0, 0, 0, *e_d, color='k', linewidth=1, arrow_length_ratio=0.25)
        tax.text(*(1.25*e_d), lab, ha='center', va='center')
    return tax


def plot_boundary(face_color='0.8', edge_color='k', edge_width=0.012, transparent=False,
                  fname=os.path.join(OUT_DIR, 'twistedBeam_boundary.png'), n_t=24):
    """
    The boundary of the beam alone (four curved faces and the end caps, opaque
    and shaded), with the view and scale of plot_field; no solve needed, only
    beam.set_params.  The edges are strips of width edge_width (0 = none) in
    edge_color on the faces, so hidden edges stay hidden.  n_t: quads across a
    face.  The image is cropped to the pixel box of the beam.
    """
    from matplotlib import colors
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    w = edge_width
    t = np.linspace(w, 1-w, n_t+1)
    s = np.linspace(w, beam.L-w, int(np.ceil(beam.L*n_t))+1)
    if w > 0:
        t, s = np.r_[0., t, 1.], np.r_[0., s, beam.L]
    V, edge = [], []
    for d, o in ((1, 0.), (1, 1.), (2, 0.), (2, 1.), (0, 0.), (0, beam.L)):
        g = [s, t, t]; g[d] = np.array([o])                     # the face coordinate d = o
        G = np.stack(np.meshgrid(*g, indexing='ij'), -1).squeeze(axis=d)
        P = to_phys(G.reshape(-1, 3)).reshape(G.shape)
        if (d == 1) != (o == 0.):                               # outward winding
            P = P[::-1]
        V.append(np.stack([P[:-1,:-1], P[1:,:-1], P[1:,1:], P[:-1,1:]], axis=2).reshape(-1, 4, 3))
        e = np.zeros((P.shape[0]-1, P.shape[1]-1), dtype=bool)
        if w > 0:
            e[[0, -1]] = True; e[:, [0, -1]] = True
        edge.append(e.ravel())
    V, edge = np.concatenate(V), np.concatenate(edge)

    # shading: ambient + diffuse, light from above and beside the camera
    nrm = np.cross(V[:,2]-V[:,0], V[:,3]-V[:,1])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    e_, a_ = np.deg2rad(ELEV+25), np.deg2rad(AZIM-30)
    light = np.array([np.cos(e_)*np.cos(a_), np.cos(e_)*np.sin(a_), np.sin(e_)])
    shade = .45+.55*np.clip(nrm @ light, 0., 1.)
    fc = np.ones((len(V), 4))
    fc[:, :3] = shade[:, None]*np.array(colors.to_rgb(face_color))
    fc[edge] = colors.to_rgba(edge_color)

    fig, ax = beam_axes()
    B = beam_bbox(fig, ax)
    # quads facing the camera only (counterclockwise in projection)
    px, py, _ = proj3d.proj_transform(*V.reshape(-1, 3).T, ax.M)
    q = np.column_stack([px, py]).reshape(-1, 4, 2)
    d1, d2 = q[:,2]-q[:,0], q[:,3]-q[:,1]
    front = d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0] > 0
    # thin edges in the face colour close the seams between antialiased quads
    ax.add_collection3d(Poly3DCollection(V[front], facecolors=fc[front], edgecolors=fc[front],
                                         linewidths=0.2, clip_on=False), autolim=False)
    fig.savefig(fname, dpi=200, transparent=transparent,
                bbox_inches=B.transformed(fig.dpi_scale_trans.inverted()).padded(0.05))
    print("boundary plot saved to", fname)
    return fig


def plot_field(OMS, uhat, kh, H, ppw=PPW, line_alpha=.0, n_sections=1, face_alpha=0.0,
               face_color='0.6', transparent=False, fname=os.path.join(OUT_DIR, 'twistedBeam_field.png'),
               edge_color='k', edge_width=0.012, device='cpu', dbg=0, cuts=None):
    """
    u on the planes y = .5 and z = .5 (interior solution, ppw points per
    wavelength) and the interface closest to x = L/2 (interface solution on its
    own nodes; interface j sits at x = (j+1) H), with the
    beam outline (corner curves, end caps, n_sections cross-sections) on top
    and the curved side faces filled with opacity face_alpha.

    The cuts y = .5 and z = .5 are sampled on boundary-fitted grids (for each
    x, from the axis out to the beam surface), and the interface is completed
    with its boundary values (the Dirichlet data of the solve), so all three
    reach exactly to the beam surface.  Their outlines are drawn as ribbons of
    width edge_width (data units; 0 = none) in edge_color, depth sorted
    together with the planes.
    No axes: a small x/y/z indicator instead; transparent=True for a
    transparent background.
    cuts: result of eval_cuts, if already computed.
    """
    import matplotlib.pyplot as plt
    from matplotlib import colors, cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

    if cuts is None:
        cuts = eval_cuts(OMS, uhat, kh, H, ppw=ppw, device=device, dbg=dbg)
    xs, x_if, planes, Us = cuts['xs'], cuts['x_if'], cuts['phys'], cuts['u']

    # one collection, so the crossing planes are depth sorted per quad
    V, c = zip(*[quads(Q, U) for Q, U in zip(planes, Us)])
    V, c = np.concatenate(V), np.concatenate(c)
    vmax = np.percentile(np.abs(c), 99.5)
    norm = colors.Normalize(-vmax, vmax); cmap = plt.get_cmap('RdBu_r')
    fc = cmap(norm(c))
    if edge_width > 0:                       # cut outlines, sorted with the planes
        Rb = outline_ribbons(xs, x_if, edge_width)
        V = np.concatenate([V, Rb])
        fc = np.concatenate([fc, np.tile(colors.to_rgba(edge_color), (len(Rb), 1))])

    # beam outline, drawn on top of the planes with opacity line_alpha
    lines = beam_lines(n_sections)

    fig, ax = beam_axes()
    ax.add_collection3d(Poly3DCollection(V, facecolors=fc, linewidths=0, antialiased=False, zorder=2,
                                         clip_on=False))   # the 3D axes box is a centred square
    ax.add_collection3d(Line3DCollection(lines, colors='0.2', alpha=line_alpha, linewidths=0.8, zorder=4,
                                         clip_on=False),
                     autolim=False)   # ragged segments break mpl 3.10 autoscale; limits set below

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
    e, a_ = np.deg2rad(ELEV), np.deg2rad(AZIM)                   # isotropic box: data-space eye
    front = nf @ np.array([np.cos(e)*np.cos(a_), np.cos(e)*np.sin(a_), np.sin(e)]) > 0
    for sel, z in ((~front, 1), (front, 3)):
        ax.add_patch(QuadFill3D(F[sel], facecolor=colors.to_rgba(face_color, face_alpha),
                                linewidth=0, zorder=z, clip_on=False))

    # colorbar and axis indicator go in the empty top-right / bottom-left
    # corners of the plot; the image is cropped to what is visible
    B = beam_bbox(fig, ax)
    field = ink_mask(fig)
    place_colorbar(fig, cm.ScalarMappable(norm=norm, cmap=cmap), field, 0.4*B.height)
    axis_indicator(fig, B)
    ax.set_visible(False)                    # ink of the colorbar and indicator alone
    crop = Bbox.union([mask_bbox(field), mask_bbox(ink_mask(fig))])
    ax.set_visible(True)
    fig.savefig(fname, dpi=200, transparent=transparent,
                bbox_inches=crop.transformed(fig.dpi_scale_trans.inverted()).padded(0.02))
    print("field plot saved to", fname)
    return fig


def plot_saved_cuts(data_file, fname=None, transparent=True, **kw):
    """
    plot_field from a save_cuts file, no solve needed.  Sets the beam
    parameters to those of the file.  fname: default data_file with extension
    .png; further arguments as in plot_field.
    """
    with np.load(data_file) as f:
        if 'u_y' not in f.files:
            raise ValueError("%s has no cuts; it must be written with --output_cuts" % data_file)
        data = {k: f[k] for k in f.files}
    beam.set_params(float(data['L']), int(data['nrot']))
    ref = [data['pts_'+name] for name in CUTS]
    cuts = dict(xs=ref[0][:, 0, 0], x_if=float(ref[2][0, 0, 0]), ref=ref,
                phys=[to_phys(q.reshape(-1, 3)).reshape(q.shape) for q in ref],
                u=[data['u_'+name] for name in CUTS])
    if fname is None:
        fname = os.path.splitext(data_file)[0]+'.png'
    return plot_field(None, None, float(data['kh']), None, fname=fname,
                      transparent=transparent, cuts=cuts, **kw)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    parser = argparse.ArgumentParser(description="Plot the cuts saved by twistedBeamTest.py --output_cuts")
    parser.add_argument('data_file', help="twistedBeam_cuts_<set-up>.npz")
    parser.add_argument('--fname', default=None, help="image file (default: data_file with extension .png)")
    args = parser.parse_args()
    plot_saved_cuts(args.data_file, fname=args.fname)
