"""
Field plot of the twisted-beam OMS solution: u on the planes y = .5, z = .5
(volume solution, evaluated with multislab.interpHPSSlabs) and the interface
closest to x = L/2 (interface solution on its own nodes).  Shared by twistedBeamTest.py and
twistedBeamInterpTest.py.
"""
import os

import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from mpl_toolkits.mplot3d import proj3d

import multislab.oms as oms
import multislab.interpHPSSlabs as interpHPSSlabs
import geometry.geom_3D.twistedBeam as beam

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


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


def plot_field(OMS, uhat, kh, H, ppw=10, line_alpha=.0, n_sections=1, face_alpha=0.0,
               face_color='0.6', fname=os.path.join(OUT_DIR, 'twistedBeam_field.png'),
               device='cpu', dbg=0):
    """
    u on the planes y = .5 and z = .5 (interior solution, ppw points per
    wavelength) and the interface closest to x = L/2 (interface solution on its
    own nodes; interface j sits at x = (j+1) H), with the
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
    vals = eval_volume(OMS, uhat, np.concatenate([r_[m] for r_, m in zip(refs, ins)]),
                       device=device, dbg=dbg)
    Us, k = [], 0
    for Q, m in zip(planes, ins):
        U = np.full(m.shape, np.nan); U[m] = vals[k:k+m.sum()]; k += m.sum()
        Us.append(U.reshape(Q.shape[:2]))

    # interface closest to x = L/2 (interface j at x = (j+1) H; with N odd two
    # are equally close and either may be taken), on its tensor grid of nodes
    x_if = (np.arange(len(OMS.slabList))+1)*H
    j = int(np.argmin(np.abs(x_if-beam.L/2)))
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
    ax.add_collection3d(Line3DCollection(lines, colors='0.2', alpha=line_alpha, linewidths=0.8, zorder=4),
                     autolim=False)   # ragged segments break mpl 3.10 autoscale; limits set below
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
    ax.set_title('u on y = 0.5, z = 0.5 (interior) and x = %g (interface)' % x_if[j])
    fig.savefig(fname, dpi=200, bbox_inches='tight')
    print("field plot saved to", fname)
    return fig
