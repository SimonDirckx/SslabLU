"""
HHPS in 3D: ordinary block nested dissection of the sparse 3D HPS skeleton
system (hpsmultidomain A_CC, Gauss-Legendre faces via c12 = 0), the 3D analogue of
HHPS2D_csr, with the same box hierarchy as HSOMS3D_csr.

    A u = b,        u = skeleton values on the interior box faces.

The unknowns are assigned to faces from their coordinates (Gauss-Legendre
faces: no nodes on face edges / corners), so the DOF sets and the hierarchy
coincide with those of HSOMS3D for the same boxes and p.  At each stage the
faces first appearing at level l are eliminated with dense block LU
(A_ee is block diagonal over them), A <- A_rr - A_re A_ee^{-1} A_er; the last
stage factors the top-level separator (nd_core.BlockND).

Usage
    H = HHPS3D(A, XY, nbx, nby, nbz, box=(0, 0, 0, 1, 1, 1));  u = H.solve(b)
    or from a built hpsmultidomain Domain_Driver D (d = 3, c12 = 0):
    H = HHPS3D_from_domain(D, nbx, nby, nbz)

Backends: 'torch' (default; nd_torch) or 'scipy' (nd_core).  Cost: dense
interface blocks, O(N^2) build in 3D (no rank compression).
"""

import numpy as np

try:
    from .nd_core import BlockND, dof_hierarchy
    from .HHPS2D_csr import gauss_face_driver, _check_dirichlet_only
except ImportError:              # imported as a top-level module
    from nd_core import BlockND, dof_hierarchy
    from HHPS2D_csr import gauss_face_driver, _check_dirichlet_only


def HHPS3D(A, XY, nbx, nby, nbz, box=(0., 0., 0., 1., 1., 1.), first=0, backend='torch',
           device='cpu', dbg=0):
    """
    Factor a 3D HPS skeleton system by block nested dissection.

    A        : sparse interior skeleton matrix (n x n).
    XY       : (n, 3) coordinates of its unknowns (row / column order of A).
    box      : (x0, y0, z0, x1, y1, z1).
    first    : first split axis (0 = x, 1 = y, 2 = z).
    backend  : 'torch' (block-sparse dense kernels, nd_torch.BlockNDTorch,
               default) or 'scipy' (nd_core.BlockND).
    device   : torch device for backend='torch'.

    Returns the factorization H;  u = H.solve(b).
    """
    dof_first, dof_iface, L, face_of, faces = dof_hierarchy(XY, (nbx, nby, nbz), box, first)
    if backend == 'torch':
        try:
            from .nd_torch import BlockNDTorch
        except ImportError:
            from nd_torch import BlockNDTorch
        H = BlockNDTorch(A, dof_first, dof_iface, L, device=device, dbg=dbg, name="HHPS3D")
    elif backend == 'scipy':
        H = BlockND(A, dof_first, dof_iface, L, dbg=dbg, name="HHPS3D")
    else:
        raise ValueError(f"unknown backend {backend!r}")
    H.face_of, H.faces = face_of, faces
    return H


def HHPS3D_from_domain(D, nbx, nby, nbz, first=0, backend='torch', device='cpu', dbg=0):
    """
    HHPS3D for a built 3D hpsmultidomain Domain_Driver D (Dirichlet, faces
    without edge / corner nodes: Gauss-Legendre via c12 = 0, see
    gauss_face_driver, or drop-corner Chebyshev).  Factors D.A_CC; the unknowns are D.XX_active[D.I_Ctot].
    Dirichlet solve:  u_C = H.solve(-D.A_CX @ g(D.XX_active[D.I_Xtot])).
    """
    _check_dirichlet_only(D)
    XX = np.asarray(D.XX_active)
    lo, hi = XX.min(axis=0), XX.max(axis=0)
    return HHPS3D(D.A_CC, np.asarray(D.XX_active[D.I_Ctot]), nbx, nby, nbz,
                  box=tuple(lo) + tuple(hi), first=first, backend=backend, device=device,
                  dbg=dbg)
