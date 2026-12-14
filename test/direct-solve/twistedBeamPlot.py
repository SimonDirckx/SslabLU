"""
Field plot of the twisted-beam OMS solution: u on the planes y = .5, z = .5
(volume solution, evaluated with multislab.interpHPSSlabs) and the interface
closest to x = L/2 (interface solution on its own nodes).  Shared by twistedBeamTest.py and
twistedBeamInterpTest.py.
"""
import os
import warnings

import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from mpl_toolkits.mplot3d import proj3d
from matplotlib.transforms import Bbox

import multislab.oms as oms
import multislab.interpHPSSlabs as interpHPSSlabs
import geometry.geom_3D.twistedBeam as beam

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PPW = 10                                # plane samples per wavelength
CUTS = ('y', 'z', 'interface')          # y = .5, z = .5, interface closest to x = L/2


def eval_volume(OMS, uhat, pts, device='cpu', dbg=0):
    """Volume solution at reference points pts (n,3): only a covering subset
    of the double slabs is solved, and only in the leaf boxes holding points.
    The leaf solves run on `device` (CPU by default, whatever device the OMS
    solve used)."""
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


def eval_cuts(OMS, uhat, kh, H, ppw=PPW, device='cpu', dbg=0):
    """
    u on the three cuts of plot_field, in the order of CUTS: the planes y = .5
    and z = .5 (grids set by the beam, kh and ppw only) and the interface
    closest to x = L/2 (its own nodes, so set by the slab set-up).
    Returns a dict: ref / phys (reference / physical points) and u, lists of
    (m,n,3) / (m,n) arrays; xs, the x samples of the planes; x_if, the position
    of the interface.
    """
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
    o = np.lexsort((pc[:,2], pc[:,1]))
    nu = len(np.unique(np.round(pc[:,1], 12))); nv = len(pc)//nu
    assert nu*nv == len(pc), "interface nodes are not a tensor grid"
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


def cuts_filename(setup):
    return ('twistedBeam_cuts_L%g_nrot%d_kh%.4f_p%d_hps%s_nds%d.npz'
            % (setup['L'], setup['nrot'], setup['kh'], setup['p'],
               'x'.join(map(str, setup['hps_boxes'])), setup['n_dslabs']))


def save_cuts(cuts, setup, out_dir=OUT_DIR):
    """Write the cuts and the set-up to out_dir/cuts_filename(setup)."""
    data = dict(setup)
    for name, ref, u in zip(CUTS, cuts['ref'], cuts['u']):
        data['pts_'+name], data['u_'+name] = ref, u
    fname = os.path.join(out_dir, cuts_filename(setup))
    np.savez(fname, **data)
    print("cuts saved to", fname)
    return fname


def load_cuts(fname, setup):
    """Read a save_cuts file for comparison with a run of the given set-up.
    Raises if it holds another problem (or plane sampling)."""
    with np.load(fname) as f:
        data = {k: f[k] for k in f.files}
    for k in ('kh', 'L', 'nrot', 'ppw'):
        if not np.isclose(data[k], setup[k], rtol=1e-12, atol=0.):
            raise ValueError("%s has %s = %s, this run has %s" % (fname, k, data[k], setup[k]))
    return data


def compare_cuts(cuts, setup, stored):
    """
    Print and return the relative 2-norm and inf-norm differences with the
    stored cuts (load_cuts), per cut and over all compared cuts together.  If
    the slab set-ups differ, the interface nodes do too: warn, and compare the
    planes y = .5 and z = .5 only.
    """
    names = list(CUTS)
    diff = ["%s: stored %s, this run %s" % (k, np.asarray(stored[k]).tolist(), np.asarray(setup[k]).tolist())
            for k in ('p', 'hps_boxes', 'n_dslabs') if not np.array_equal(stored[k], setup[k])]
    if diff:
        warnings.warn("slab set-ups do not match (%s): the interface cut is not compared"
                      % "; ".join(diff), stacklevel=2)
        names.remove('interface')
    pairs = {}
    for name, ref, u in zip(CUTS, cuts['ref'], cuts['u']):
        if name in names:
            if ref.shape != stored['pts_'+name].shape or not np.allclose(ref, stored['pts_'+name]):
                raise ValueError("cut %s: stored points differ from those of this run" % name)
            pairs[name] = (u.ravel(), stored['u_'+name].ravel())
    pairs['all compared'] = tuple(np.concatenate(v) for v in zip(*pairs.values()))
    errs = {}
    print("%-14s%16s%16s" % ("cut", "rel 2-norm", "rel inf-norm"))
    for name, (u, v) in pairs.items():
        errs[name] = tuple(np.linalg.norm(u-v, o)/np.linalg.norm(v, o) for o in (2, np.inf))
        print("%-14s%16.3e%16.3e" % ((name,)+errs[name]))
    return errs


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

    r = np.sqrt(.5)                          # half-diagonal of the cross-section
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
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')             # whole figure, cropped below
    ax.computed_zorder = False                                   # draw by zorder
    ax.add_collection3d(Poly3DCollection(V, facecolors=fc, linewidths=0, antialiased=False, zorder=2,
                                         clip_on=False))   # the 3D axes box is a centred square
    ax.add_collection3d(Line3DCollection(lines, colors='0.2', alpha=line_alpha, linewidths=0.8, zorder=4,
                                         clip_on=False),
                     autolim=False)   # ragged segments break mpl 3.10 autoscale; limits set below
    ax.set_axis_off()
    ax.set_xlim(0, beam.L); ax.set_ylim(.5-r, .5+r); ax.set_zlim(.5-r, .5+r)
    ax.set_box_aspect((beam.L, 2*r, 2*r), zoom=1.3)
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
                                linewidth=0, zorder=z, clip_on=False))

    # pixel box of the beam (corner curves + end caps); colorbar and axis
    # indicator go in its empty top-right / bottom-left corners
    fig.canvas.draw()
    P = np.concatenate([lines[i] for i in range(4)] + [lines[4], lines[-1]])
    px, py, _ = proj3d.proj_transform(*P.T, ax.M)
    Pd = ax.transData.transform(np.column_stack([px, py]))
    B = Bbox.from_extents(*Pd.min(axis=0), *Pd.max(axis=0))
    W, Hf = fig.bbox.width, fig.bbox.height
    cax = fig.add_axes([(B.x1-0.07*B.width)/W, (B.y1-0.4*B.height)/Hf, 0.012, 0.4*B.height/Hf])
    fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    sz = 0.3*min(B.width, B.height)
    tax = fig.add_axes([(B.x0+0.06*B.width)/W, (B.y0+0.08*B.height)/Hf, sz/W, sz/Hf], projection='3d')
    tax.set_axis_off(); tax.view_init(elev=elev, azim=azim); tax.set_box_aspect((1, 1, 1))
    tax.set_xlim(0, 1); tax.set_ylim(0, 1); tax.set_zlim(0, 1)
    for d, lab in enumerate('xyz'):
        e_d = np.eye(3)[d]
        tax.quiver(0, 0, 0, *e_d, color='k', linewidth=1, arrow_length_ratio=0.25)
        tax.text(*(1.25*e_d), lab, ha='center', va='center')

    renderer = fig.canvas.get_renderer()
    crop = Bbox.union([B, cax.get_tightbbox(renderer), tax.get_tightbbox(renderer)])
    fig.savefig(fname, dpi=200, transparent=transparent,
                bbox_inches=crop.transformed(fig.dpi_scale_trans.inverted()).padded(0.05))
    print("field plot saved to", fname)
    return fig
