"""
HSOMS in 3D: normalized nested dissection of the 3D SOMS system
(SOMS3D_csr), the 3D analogue of HSOMS2D_csr (domino paper, Sec. 2-3).

    Sii u_i = rhs,      rhs = -Sib u_b + ftild[Ii].

nbx x nby x nbz boxes (powers of 2), L = log2(nbx nby nbz) levels, split
direction cycling x, y, z (x first by default); level 1 = the plane x = Lx/2,
the top-level separator.  Each box face carries p x p Gauss-Legendre DOFs; the
DOFs are assigned to faces from their coordinates.  At each stage the faces
that first appear at level l (S_ee = I) are eliminated, T = S_rr - S_re S_er,
and T is normalized by the inverse of its block diagonal over the level-(l-1)
interfaces (nd_core.NormalizedND).  After stage L - 1 the system on the
top-level separator is I.

Usage
    H, Sib, ftild, XY, Ii, Ib = HSOMS3D_solver(p, p, p, nb, nb, nb, coeffs=...)
    u_i = H.solve(-Sib @ g + ftild[Ii])

    or, for an assembled Sii:  H = HSOMS3D(Sii, XYtot[Ii], nbx, nby, nbz, (Lx, Ly, Lz))

Backends: 'torch' (default; block-sparse dense kernels on CPU or GPU, nd_torch)
or 'scipy' (nd_core).  Cost: dense interface blocks, O(N^2) build in 3D (no
rank compression).
"""

try:
    from .nd_core import NormalizedND, dof_hierarchy
    from . import SOMS3D_csr as soms3d
except ImportError:              # imported as a top-level module
    from nd_core import NormalizedND, dof_hierarchy
    import SOMS3D_csr as soms3d


def HSOMS3D(Sii, XY, nbx, nby, nbz, lengths=(1., 1., 1.), first=0, backend='torch',
            device='cpu', keep_systems=False, dbg=0, expl_inverse=False):
    """
    Factor the 3D SOMS system by normalized nested dissection.

    Sii      : interior 3D SOMS matrix (rows / columns ordered as XY).
    XY       : (n_i, 3) coordinates of the interior DOFs (XYtot[Ii]).
    lengths  : (Lx, Ly, Lz); the domain is [0, Lx] x [0, Ly] x [0, Lz].
    first    : first split axis (0 = x, 1 = y, 2 = z).
    backend  : 'torch' (block-sparse dense kernels, nd_torch.NormalizedNDTorch,
               default) or 'scipy' (nd_core.NormalizedND).
    device   : torch device for backend='torch' ('cpu', 'cuda', ...).
    keep_systems : keep S^(k) of every stage (scipy backend only).
    expl_inverse : torch backend: apply D^{-1} as explicit inverses (matrix
               products) in both the factorization and the solve instead of
               through LU factors (faster, less stable near resonances; default False).

    Returns the factorization H;  u_i = H.solve(rhs).
    """
    Lx, Ly, Lz = lengths
    dof_first, dof_iface, L, face_of, faces = dof_hierarchy(
        XY, (nbx, nby, nbz), (0., 0., 0., Lx, Ly, Lz), first)
    if backend == 'torch':
        try:
            from .nd_torch import NormalizedNDTorch
        except ImportError:
            from nd_torch import NormalizedNDTorch
        H = NormalizedNDTorch(Sii, dof_first, dof_iface, L, device=device, dbg=dbg,
                              name="HSOMS3D", expl_inverse=expl_inverse)
    elif backend == 'scipy':
        H = NormalizedND(Sii, dof_first, dof_iface, L, keep_systems=keep_systems,
                         dbg=dbg, name="HSOMS3D")
    else:
        raise ValueError(f"unknown backend {backend!r}")
    H.face_of, H.faces = face_of, faces
    return H


def HSOMS3D_solver(px, py, pz, nbx, nby, nbz, Lx=1., Ly=1., Lz=1., first=0,
                   backend='torch', device='cpu', keep_systems=False, dbg=0,
                   expl_inverse=False, **soms_kwargs):
    """
    Assemble the 3D SOMS system (SOMS3D_csr.SOMS_solver_sparse; soms_kwargs
    passed on: coeffs, ct_pde, forcing, p_cheb_const, p_factor, weighted) and
    factor it by normalized nested dissection.

    Returns H, Sib, ftild, XYtot, Ii, Ib;  u_i = H.solve(-Sib @ u_b + ftild[Ii]).
    """
    Sii, Sib, ftild, XYtot, Ii, Ib = soms3d.SOMS_solver_sparse(
        px, py, pz, nbx, nby, nbz, Lx, Ly, Lz, dbg=dbg, **soms_kwargs)
    H = HSOMS3D(Sii, XYtot[Ii], nbx, nby, nbz, (Lx, Ly, Lz), first=first, backend=backend,
                device=device, keep_systems=keep_systems, dbg=dbg, expl_inverse=expl_inverse)
    return H, Sib, ftild, XYtot, Ii, Ib
