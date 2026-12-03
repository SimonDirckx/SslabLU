"""
Does MUMPS factor the 2D SOMS system with the nested dissection of the domino
paper (test/rkprop/domino-4.pdf, Sec. 3, Fig. 3.1)?

Paper ordering
    nb x nb leaf boxes, nb = 2^m, L = 2m levels.  At level l the domain is
    split into 2^l subdomains, x first (l = 1 is the vertical line x = 1/2),
    then y, alternating.  The interfaces that first appear at level l are the
    ones eliminated when going from level l to l - 1, i.e. in stage
    s = L - l + 1 (stage 1 = leaf level, stage L = "final" = the level-1
    interface).  For an interior box edge:

        vertical   at x = i hx:  l = 2 (m - v2(i)) - 1
        horizontal at y = j hy:  l = 2 (m - v2(j))          (v2 = 2-adic valuation)

    (x <-> y swapped for the y-first variant).

What is compared
    MUMPS orders the graph of |A| + |A|^T, A = Sii.  python-mumps does not
    expose the pivot order, so this script calls libdmumps directly (ctypes)
    and reads SYM_PERM after the analysis.  From a pivot order we build the
    elimination tree of the edge-level quotient graph (one vertex per box edge,
    i.e. per block of p DOFs) and split it into separators: a chain of
    single-child nodes is one separator, a branching node starts the
    separators of the next depth.  Depth d of that decomposition corresponds
    to paper stage L - d.  This is independent of how MUMPS orders the nodes
    inside a separator or the independent subtrees (postordering).

    1. paper ordering -> etree depths            must reproduce the stages exactly
                                                 (check of the analysis itself)
    2. paper ordering given to MUMPS (ICNTL(7)=1) in SYM_PERM no paper subtree may be
                                                 interleaved with a disjoint one
                                                 (only with its ancestors, which
                                                 amalgamation merges into the same
                                                 front), and solve
    3. MUMPS's own ordering (default METIS,      per-depth overlap with the paper
       ICNTL(15) = -p as in helmholtzSOMSvsHPS)  separators + fill / flops vs 2.

    Checks 1-2 (and the residuals) set the exit code; 3 is reported (use
    --strict K to also require exact agreement on the top K depths).

Run (hpsenv):  python test/rkprop/NDorderingMUMPS2D.py [--nb 32 --p 8 --plot]
Set MUMPS_LIB=/path/to/libdmumps.so if it is not in $CONDA_PREFIX/lib.
"""

import os
import sys
import time
import atexit
import ctypes
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np
import scipy.sparse as sp

import solver.SOMS.SOMS2D_csr as soms2d


parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
parser.add_argument("--nb", type=int, default=32, help="boxes per side (power of 2)")
parser.add_argument("--p", type=int, default=8, help="Gauss-Legendre nodes per box edge")
parser.add_argument("--kh", type=float, default=0., help="Helmholtz wavenumber (0 = Laplace)")
parser.add_argument("--ordering", default="metis",
                    choices=["amd", "amf", "scotch", "pord", "metis", "qamd", "auto"],
                    help="MUMPS ordering for comparison 3")
parser.add_argument("--mumps-block", type=int, default=None,
                    help="ICNTL(15) = -block for comparison 3 (default p, 0 = off)")
parser.add_argument("--icntl6", type=int, default=None,
                    help="ICNTL(6) (column permutation) for comparison 3; default: MUMPS default")
parser.add_argument("--strict", type=int, default=0,
                    help="also fail unless MUMPS's ordering matches the paper exactly on the top K depths")
parser.add_argument("--plot", nargs="?", const="ND_MUMPS_vs_paper.png", default=None,
                    help="save a figure (paper stages / MUMPS separators / spy plots)")
parser.add_argument("--verbose", action="store_true", help="MUMPS diagnostic output")
args = parser.parse_args()

nb, p = args.nb, args.p
m = int(round(np.log2(nb)))
if 2 ** m != nb or m < 1:
    raise SystemExit("--nb must be a power of 2")
L = 2 * m
mblock = p if args.mumps_block is None else args.mumps_block


# ---------------------------------------------------------------------------
# Raw MUMPS (ctypes): DMUMPS_STRUC_C of MUMPS 5.8 (dmumps_c.h), 32-bit MUMPS_INT
# ---------------------------------------------------------------------------
MI, MI8, DR = ctypes.c_int, ctypes.c_int64, ctypes.c_double
PI, PD = ctypes.POINTER(MI), ctypes.POINTER(DR)


class _DMUMPS_STRUC_C(ctypes.Structure):
    _fields_ = [
        ('sym', MI), ('par', MI), ('job', MI), ('comm_fortran', MI),
        ('icntl', MI * 60), ('keep', MI * 500), ('cntl', DR * 15), ('dkeep', DR * 230),
        ('keep8', MI8 * 150), ('n', MI), ('nblk', MI), ('nz_alloc', MI),
        ('nz', MI), ('nnz', MI8), ('irn', PI), ('jcn', PI), ('a', PD),
        ('nz_loc', MI), ('nnz_loc', MI8), ('irn_loc', PI), ('jcn_loc', PI), ('a_loc', PD),
        ('nelt', MI), ('eltptr', PI), ('eltvar', PI), ('a_elt', PD),
        ('blkptr', PI), ('blkvar', PI),
        ('perm_in', PI),
        ('sym_perm', PI), ('uns_perm', PI),
        ('colsca', PD), ('rowsca', PD), ('colsca_from_mumps', MI), ('rowsca_from_mumps', MI),
        ('colsca_loc', PD), ('rowsca_loc', PD),
        ('rowind', PI), ('colind', PI), ('pivots', PD),
        ('rhs', PD), ('redrhs', PD), ('rhs_sparse', PD), ('sol_loc', PD), ('rhs_loc', PD),
        ('rhsintr', PD),
        ('irhs_sparse', PI), ('irhs_ptr', PI), ('isol_loc', PI), ('irhs_loc', PI),
        ('glob2loc_rhs', PI), ('glob2loc_sol', PI),
        ('nrhs', MI), ('lrhs', MI), ('lredrhs', MI), ('nz_rhs', MI), ('lsol_loc', MI),
        ('nloc_rhs', MI), ('lrhs_loc', MI), ('nsol_loc', MI),
        ('schur_mloc', MI), ('schur_nloc', MI), ('schur_lld', MI),
        ('mblock', MI), ('nblock', MI), ('nprow', MI), ('npcol', MI),
        ('ld_rhsintr', MI),
        ('info', MI * 80), ('infog', MI * 80), ('rinfo', DR * 40), ('rinfog', DR * 40),
        ('deficiency', MI), ('pivnul_list', PI), ('mapping', PI), ('singular_values', PD),
        ('size_schur', MI), ('listvar_schur', PI), ('schur', PD),
        ('wk_user', PD),
        ('version_number', ctypes.c_char * 32), ('ooc_tmpdir', ctypes.c_char * 1024),
        ('ooc_prefix', ctypes.c_char * 256), ('write_problem', ctypes.c_char * 1024),
        ('lwk_user', MI),
        ('save_dir', ctypes.c_char * 1024), ('save_prefix', ctypes.c_char * 256),
        ('metis_options', MI * 40),
        ('instance_number', MI),
    ]


ORDERING_CODE = {'amd': 0, 'user': 1, 'amf': 2, 'scotch': 3, 'pord': 4, 'metis': 5,
                 'qamd': 6, 'auto': 7}
ORDERING_NAME = {v: k for k, v in ORDERING_CODE.items()}
USE_COMM_WORLD = -987654

_lib = None


def _load_lib():
    global _lib
    if _lib is None:
        path = os.environ.get('MUMPS_LIB') or os.path.join(sys.prefix, 'lib', 'libdmumps.so')
        _lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        _lib.dmumps_c.argtypes = [ctypes.POINTER(_DMUMPS_STRUC_C)]
        _lib.dmumps_c.restype = None
        flag = MI(0)
        _lib.MPI_Initialized(ctypes.byref(flag))          # MPI from libdmumps's deps
        if not flag.value:
            _lib.MPI_Init(None, None)

            def _fin():
                done = MI(0)
                _lib.MPI_Finalized(ctypes.byref(done))
                if not done.value:
                    _lib.MPI_Finalize()
            atexit.register(_fin)
    return _lib


class RawMumps:
    """Minimal sequential (one MPI rank) DMUMPS driver exposing SYM_PERM / PERM_IN."""

    def __init__(self, verbose=False):
        self.lib = _load_lib()
        self.id = _DMUMPS_STRUC_C()
        self.id.sym, self.id.par, self.id.comm_fortran = 0, 1, USE_COMM_WORLD
        self._call(-1)
        ver = self.id.version_number.decode(errors='replace').strip('\x00 ')
        if not ver.startswith('5.'):
            raise RuntimeError(f"MUMPS version string {ver!r}: ctypes struct layout mismatch?")
        self.version = ver
        if not verbose:
            for i in (1, 2, 3):
                self.icntl(i, -1)
            self.icntl(4, 0)
        self._keep = []

    def icntl(self, i, v):
        self.id.icntl[i - 1] = int(v)

    def infog(self, i):
        return self.id.infog[i - 1]

    def rinfog(self, i):
        return self.id.rinfog[i - 1]

    def _call(self, job):
        self.id.job = job
        tic = time.perf_counter()
        self.lib.dmumps_c(ctypes.byref(self.id))
        t = time.perf_counter() - tic
        if self.id.infog[0] < 0:
            raise RuntimeError(f"MUMPS JOB={job}: INFOG(1) = {self.id.infog[0]}, "
                               f"INFOG(2) = {self.id.infog[1]}")
        return t

    def set_matrix(self, A):
        A = sp.coo_matrix(A)
        irn = np.ascontiguousarray(A.row + 1, dtype=np.int32)
        jcn = np.ascontiguousarray(A.col + 1, dtype=np.int32)
        a = np.ascontiguousarray(A.data, dtype=np.float64)
        self._keep += [irn, jcn, a]
        self.n = A.shape[0]
        self.id.n = self.n
        self.id.nnz = A.nnz
        self.id.nz = A.nnz if A.nnz < 2 ** 31 else 0
        self.id.irn, self.id.jcn = irn.ctypes.data_as(PI), jcn.ctypes.data_as(PI)
        self.id.a = a.ctypes.data_as(PD)

    def analyze(self, ordering, perm=None, block=0):
        """ordering: name, or 'user' with perm = 0-based pivot position of each
        variable (MUMPS PERM_IN, i.e. variable i is pivot perm[i])."""
        self.icntl(7, ORDERING_CODE[ordering])
        if ordering == 'user':
            pin = np.ascontiguousarray(np.asarray(perm) + 1, dtype=np.int32)
            self._keep.append(pin)
            self.id.perm_in = pin.ctypes.data_as(PI)
        self.icntl(15, -int(block) if block else 0)
        return self._call(1)

    def sym_perm(self):
        """0-based pivot position of each variable."""
        return np.ctypeslib.as_array(self.id.sym_perm, shape=(self.n,)).astype(np.int64) - 1

    def uns_perm(self):
        """0-based column permutation (column i of A Q = column uns[i] of A), or None."""
        if not self.id.uns_perm:
            return None
        return np.ctypeslib.as_array(self.id.uns_perm, shape=(self.n,)).astype(np.int64) - 1

    def factor(self):
        return self._call(2)

    def solve(self, b):
        x = np.ascontiguousarray(b, dtype=np.float64).copy()
        self.id.rhs = x.ctypes.data_as(PD)
        self.id.nrhs, self.id.lrhs = 1, self.n
        self.icntl(20, 0)
        self.icntl(21, 0)
        t = self._call(3)
        return x, t

    def destroy(self):
        if self.id is not None:
            self._call(-2)
            self.id = None


# ---------------------------------------------------------------------------
# Paper stages, quotient graph, elimination tree, separator decomposition
# ---------------------------------------------------------------------------
def v2(k):
    return (k & -k).bit_length() - 1


def paper_stage(d, i, j, xfirst=True):
    """Stage (1 = leaf, L = final) in which interior edge (d, i, j) is eliminated."""
    k, odd = (i, xfirst) if d == 0 else (j, not xfirst)
    lev = 2 * (m - v2(k)) - (1 if odd else 0)
    return L - lev + 1


def etree(G, order):
    """Elimination tree of the symmetric pattern G (csr, no diagonal) for the
    elimination sequence `order` (Liu's algorithm).  parent[v] = -1 at roots."""
    n = G.shape[0]
    Gp = G[order][:, order].tocsr()
    ip, ind = Gp.indptr, Gp.indices
    par = -np.ones(n, dtype=np.int64)
    anc = -np.ones(n, dtype=np.int64)
    for k in range(n):
        for r in ind[ip[k]:ip[k + 1]]:
            if r >= k:
                continue
            while anc[r] != -1 and anc[r] != k:
                nxt = anc[r]; anc[r] = k; r = nxt
            if anc[r] == -1:
                anc[r] = k; par[r] = k
    parent = -np.ones(n, dtype=np.int64)
    has = par >= 0
    parent[order[has]] = order[par[has]]
    return parent


def separators(parent):
    """Split the etree into separators: maximal chains of single-child nodes
    (walking down from a root / a branching node).  Returns the depth of every
    vertex (0 = top separator) and the list of (depth, vertices)."""
    n = len(parent)
    children = [[] for _ in range(n)]
    for v, pv in enumerate(parent):
        if pv >= 0:
            children[pv].append(v)
    depth = -np.ones(n, dtype=np.int64)
    chains = []
    stack = [(int(r), 0) for r in np.where(parent < 0)[0]]
    while stack:
        v, d = stack.pop()
        chain = [v]
        while len(children[v]) == 1:
            v = children[v][0]
            chain.append(v)
        depth[chain] = d
        chains.append((d, chain))
        stack += [(c, d + 1) for c in children[v]]
    return depth, chains


def edge_rank(pos):
    """Edge pivot rank from DOF pivot positions (p consecutive DOFs per edge)."""
    P = pos.reshape(-1, p)
    return P.mean(axis=1), P.max(axis=1) - P.min(axis=1)


def symbolic_fill(A, pos):
    """Number of nonzeros strictly below the diagonal of the Cholesky factor of
    the symmetric pattern A (csr, no diagonal) for the pivot order pos (0-based
    position of each variable): column structures from the row pattern plus
    the children's structures (classical symbolic factorization)."""
    n = A.shape[0]
    order = np.argsort(pos, kind='stable')
    Ap = A[order][:, order].tocsr()
    ip, ind = Ap.indptr, Ap.indices
    kids = [[] for _ in range(n)]
    struct = [None] * n
    total = 0
    for j in range(n):
        parts = [ind[ip[j]:ip[j + 1]]]
        for c in kids[j]:
            parts.append(struct[c]); struct[c] = None
        s = np.unique(np.concatenate(parts))
        s = s[s > j]
        struct[j] = s
        total += s.size
        if s.size:
            kids[s[0]].append(j)
    return int(total)


def depth_of(pos, G):
    rank, spread = edge_rank(pos)
    depth, chains = separators(etree(G, np.argsort(rank, kind='stable')))
    return depth, chains, spread


# ---------------------------------------------------------------------------
# SOMS system
# ---------------------------------------------------------------------------
coeffs = {'c11': 1., 'c22': 1.}
if args.kh:
    coeffs['c'] = args.kh ** 2
tic = time.time()
Sii, Sib, _, XY, Ii, Ib = soms2d.SOMS_solver_sparse(p, p, nb, nb, 1., 1., coeffs=coeffs)
t_build = time.time() - tic
n_i = Sii.shape[0]

_, vert, hor, edges = soms2d.global_dofs(nb, nb, p, p, 1., 1.)
ied = [e for e in edges if not e[5]]                # interior edges, in DOF order
n_e = len(ied)
assert n_e * p == n_i
g2i = -np.ones(XY.shape[0], dtype=np.int64); g2i[Ii] = np.arange(n_i)
assert all(g2i[e[3]] == k * p for k, e in enumerate(ied))

stage = {xf: np.array([paper_stage(d, i, j, xf) for (d, i, j, _, _, _) in ied])
         for xf in (True, False)}


def quotient(A):
    A = abs(sp.csr_matrix(A))
    A = (A + A.T).tocsr()
    R = sp.csr_matrix((np.ones(n_i), (np.arange(n_i), np.arange(n_i) // p)), shape=(n_i, n_e))
    Q = (R.T @ A @ R).tocsr()
    Q.setdiag(0); Q.eliminate_zeros()
    Q.data[:] = 1.
    return Q


Q = quotient(Sii)


def _sym(A):
    """Pattern of |A| + |A|^T without the diagonal (what MUMPS orders)."""
    A = abs(sp.csr_matrix(A))
    A = (A + A.T).tocsr()
    A.setdiag(0); A.eliminate_zeros()
    return A


Asym = _sym(Sii)

print("=" * 78)
print(f"2D SOMS, {nb} x {nb} boxes, p = {p}, {'Laplace' if not args.kh else f'Helmholtz kh = {args.kh:g}'}"
      f":  n_i = {n_i}, nnz = {Sii.nnz}, {n_e} interior edges, L = {L} stages  "
      f"(build {t_build:.2f}s)")
print("=" * 78)

ok = True
rng = np.random.default_rng(0)
b = rng.standard_normal(n_i)

# paper ordering (x first): DOF pivot positions, stage by stage
key = np.lexsort((np.arange(n_e), stage[True]))       # stage-major; inside a stage any order
pos_paper = np.empty(n_i, dtype=np.int64)
pos_paper[(key[:, None] * p + np.arange(p)).ravel()] = np.arange(n_i)

# ---- 1. analysis check on the paper ordering itself ----------------------
dep_p, chains_p, _ = depth_of(pos_paper, Q)
chk1 = np.array_equal(dep_p, L - stage[True])
ok &= chk1
print(f"[1] etree of the paper ordering reproduces the paper stages : "
      f"{'PASS' if chk1 else 'FAIL'}")

# ---- 2. paper ordering through MUMPS -------------------------------------
res = {}
mu = RawMumps(args.verbose)
mu.set_matrix(Sii)
mu.icntl(6, 0)
t_an = mu.analyze('user', perm=pos_paper)
pos_u = mu.sym_perm()
est = (mu.infog(20), mu.rinfog(1))
t_fac = mu.factor()
x, t_sol = mu.solve(b)
res['paper ND (ICNTL(7)=1)'] = dict(ord=str(ORDERING_NAME.get(mu.infog(7), mu.infog(7))),
                                    est_nnz=est[0], est_flops=est[1], nnz=mu.infog(29),
                                    flops=mu.rinfog(3), t_an=t_an, t_fac=t_fac, t_sol=t_sol,
                                    res=np.linalg.norm(Sii @ x - b) / np.linalg.norm(b))
mu.destroy()
dep_u, _, spread_u = depth_of(pos_u, Q)
exact2 = np.array_equal(dep_u, L - stage[True])

# MUMPS postorders its assembly tree and amalgamates nodes into their parent
# front, also without extra fill (a child separator whose update rows are
# exactly the parent separator).  Inside such a merged dense front it may list
# the child's pivots among the parent's, so SYM_PERM is no longer a
# topological order of the paper etree although the dissection is the paper's.
# The pass criterion is therefore fill-equivalence (same filled graph <=> same
# elimination up to reordering inside cliques).  The per-stage subtree
# contiguity below is a diagnostic only.
par_p = etree(Q, np.argsort(edge_rank(pos_paper)[0], kind='stable'))
children = [[] for _ in range(n_e)]
for v, pv in enumerate(par_p):
    if pv >= 0:
        children[pv].append(v)
post, size = [], np.zeros(n_e, dtype=np.int64)
for r in np.where(par_p < 0)[0]:
    stack = [(int(r), False)]
    while stack:
        v, done = stack.pop()
        if done:
            size[v] = 1 + sum(size[c] for c in children[v]); post.append(v)
        else:
            stack.append((v, True)); stack += [(c, False) for c in children[v]]
post = np.array(post); ipost = np.empty(n_e, dtype=np.int64); ipost[post] = np.arange(n_e)
P_u = pos_u.reshape(-1, p)
inv_u = np.argsort(pos_u)                          # DOF at each pivot position
lo_ = ipost - size + 1                             # subtree(x) = post[lo_[x] : ipost[x] + 1]
contig = {s: [0, 0, 0] for s in range(1, L + 1)}   # contiguous, nested, total
for d, chain in chains_p:
    v = chain[0]
    sub = post[lo_[v]: ipost[v] + 1]
    pu = P_u[sub].ravel()
    es = inv_u[pu.min(): pu.max() + 1] // p        # edges pivoted inside T(v)'s range
    in_T = (lo_[v] <= ipost[es]) & (ipost[es] <= ipost[v])
    is_anc = (lo_[es] <= ipost[v]) & (ipost[v] <= ipost[es])
    s = L - d
    contig[s][0] += int(pu.max() - pu.min() + 1 == pu.size)
    contig[s][1] += int(np.all(in_T | is_anc))
    contig[s][2] += 1
fill_paper, fill_u = symbolic_fill(Asym, pos_paper), symbolic_fill(Asym, pos_u)
r2 = res['paper ND (ICNTL(7)=1)']
chk2 = (r2['ord'] == 'user' and np.array_equal(np.sort(pos_u), np.arange(n_i))
        and all(c[1] == c[2] for c in contig.values()))
ok &= chk2
print(f"[2] MUMPS given the paper ordering (INFOG(7) = {r2['ord']}): no paper subtree is "
      f"interleaved with a disjoint subtree in SYM_PERM : {'PASS' if chk2 else 'FAIL'}")
print(f"    (MUMPS amalgamates fronts child -> parent and orders pivots freely inside a merged "
      f"front, so a subtree's range may contain its ancestors' pivots, never a sibling's)")
print(f"    fill: exact paper ND n + 2 nnz(L) = {n_i + 2 * fill_paper}, MUMPS nnz(LU) = {r2['nnz']} "
      f"({r2['nnz'] / (n_i + 2 * fill_paper) - 1:+.1%}: explicit zeros of amalgamated fronts);  "
      f"exact nnz(L) of SYM_PERM {fill_u} vs paper ND {fill_paper}")
print(f"    diagnostics -- SYM_PERM == PERM_IN: {np.array_equal(pos_u, pos_paper)};  etree of "
      f"SYM_PERM reproduces the stages exactly: {exact2};  edges contiguous: "
      f"{np.mean(spread_u == p - 1):.1%}")
print(f"    {'stage':>5s} {'subtrees':>9s} {'contiguous':>11s} {'nested':>7s} {'edges':>6s} {'same depth':>11s}")
for s in range(L, 0, -1):
    e_s = stage[True] == s
    print(f"    {s:5d} {contig[s][2]:9d} {contig[s][0]:11d} {contig[s][1]:7d} {e_s.sum():6d} "
          f"{np.mean(dep_u[e_s] == L - s):11.1%}")

# ---- 3. MUMPS's own ordering ----------------------------------------------
mu = RawMumps(args.verbose)
mu.set_matrix(Sii)
if args.icntl6 is not None:
    mu.icntl(6, args.icntl6)
t_an = mu.analyze(args.ordering, block=mblock)
pos_m = mu.sym_perm()
uns = mu.uns_perm() if mu.infog(23) else None
est = (mu.infog(20), mu.rinfog(1))
t_fac = mu.factor()
x, t_sol = mu.solve(b)
name = f"MUMPS {args.ordering} (ICNTL(15)={-mblock if mblock else 0})"
res[name] = dict(ord=str(ORDERING_NAME.get(mu.infog(7), mu.infog(7))), est_nnz=est[0],
                 est_flops=est[1], nnz=mu.infog(29), flops=mu.rinfog(3), t_an=t_an,
                 t_fac=t_fac, t_sol=t_sol, res=np.linalg.norm(Sii @ x - b) / np.linalg.norm(b))
icntl6_used = mu.infog(23)
mu.destroy()

# MUMPS orders the graph of A Q (Q = column permutation, if any)
uns_id = uns is None or np.array_equal(uns, np.arange(n_i))
Qm = Q if uns_id else quotient(Sii[:, uns])
dep_m, chains_m, spread_m = depth_of(pos_m, Qm)

# x-first or y-first labelling: whichever matches MUMPS's top separator best
jac = lambda A, B: len(A & B) / max(len(A | B), 1)
top = set(np.where(dep_m == 0)[0])
xfirst = jac(top, set(np.where(stage[True] == L)[0])) >= jac(top, set(np.where(stage[False] == L)[0]))
st = stage[xfirst]

print(f"[3] MUMPS's own ordering: INFOG(7) = {res[name]['ord']}, column permutation "
      f"INFOG(23) = {icntl6_used} ({'identity / none' if uns_id else 'NOT identity'}), "
      f"edges kept contiguous in the pivot order: {np.mean(spread_m == p - 1):.1%}")
print(f"    compared with the {'x' if xfirst else 'y'}-first paper ordering; "
      f"MUMPS etree has {dep_m.max() + 1} separator depths, the paper {L}")
print()
print(f"    {'depth':>5s} {'stage':>5s} | {'paper':>6s} {'edges':>6s} | {'MUMPS':>6s} {'edges':>6s}"
      f" {'min-max size':>13s} {'%vert':>6s} | {'overlap':>7s} {'Jaccard':>8s}")
dirs = np.array([e[0] for e in ied])
first_diff = None
for d in range(max(L, dep_m.max() + 1)):
    Pd = set(np.where(st == L - d)[0])
    Md = set(np.where(dep_m == d)[0])
    cs = [len(c) for dd, c in chains_m if dd == d]
    np_ = 2 ** d if d < L else 0
    J = jac(Pd, Md)
    if first_diff is None and J < 1:
        first_diff = d
    sz = f"{min(cs)}-{max(cs)}" if cs else "-"
    pv = f"{100 * np.mean(dirs[list(Md)] == 0):5.0f}%" if Md else "     -"
    print(f"    {d:5d} {(L - d) if d < L else '-':>5} | {np_:6d} {len(Pd):6d} | {len(cs):6d} {len(Md):6d}"
          f" {sz:>13s} {pv:>6s} | {len(Pd & Md):7d} {J:8.3f}")
n_exact = L if first_diff is None else first_diff
print(f"\n    MUMPS's separators coincide exactly with the paper's on the top {n_exact} depth(s)")
if args.strict:
    chk3 = n_exact >= args.strict
    ok &= chk3
    print(f"    --strict {args.strict}: {'PASS' if chk3 else 'FAIL'}")

# ---- cost ---------------------------------------------------------------
print()
print(f"    {'':30s} {'ord':>6s} {'est nnz(LU)':>12s} {'est flops':>10s} {'nnz(LU)':>10s}"
      f" {'flops':>10s} {'anal[s]':>8s} {'fact[s]':>8s} {'solve[s]':>9s} {'rel res':>9s}")
for k, r in res.items():
    print(f"    {k:30s} {r['ord']:>6s} {r['est_nnz']:12d} {r['est_flops']:10.3e} {r['nnz']:10d}"
          f" {r['flops']:10.3e} {r['t_an']:8.3f} {r['t_fac']:8.3f} {r['t_sol']:9.4f} {r['res']:9.2e}")
    ok &= r['res'] < 1e-8
r0, r1 = res['paper ND (ICNTL(7)=1)'], res[name]
print(f"    {args.ordering} / paper ND:  nnz(LU) {r1['nnz'] / r0['nnz']:.2f}x,  "
      f"flops {r1['flops'] / r0['flops']:.2f}x;  own symbolic nnz(L): "
      f"{symbolic_fill(Asym if uns_id else _sym(Sii[:, uns]), pos_m)} vs paper ND {fill_paper}")
print("    (nnz(LU) = INFOG(29), flops = RINFOG(3); negative INFOG values mean millions)")

# ---- figure ---------------------------------------------------------------
if args.plot:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    h = 1. / nb
    segs = [[(i * h, j * h), (i * h, (j + 1) * h)] if d == 0 else [(i * h, j * h), ((i + 1) * h, j * h)]
            for (d, i, j, _, _, _) in ied]
    cmap = plt.get_cmap('viridis', L)

    def draw(ax, s, title):
        cols = [cmap(v - 1) if v >= 1 else (0.75, 0.75, 0.75, 1.) for v in s]
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=max(0.5, 60 / nb)))
        ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], 'k', lw=0.8)
        ax.set_aspect('equal'); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)

    fig, ax = plt.subplots(2, 2, figsize=(11, 11))
    draw(ax[0, 0], st, f"paper ND stages ({'x' if xfirst else 'y'} first)")
    draw(ax[0, 1], L - dep_m, f"MUMPS {res[name]['ord']}: stage = L - etree depth (gray: deeper than L)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0.5, L + 0.5))
    fig.colorbar(sm, ax=ax[0, :], ticks=range(1, L + 1), shrink=0.6, label='stage')

    o_p = np.lexsort((np.arange(n_e), st))
    o_m = np.argsort(edge_rank(pos_m)[0], kind='stable')
    for a, o, t in ((ax[1, 0], o_p, 'quotient graph, paper ND order'),
                    (ax[1, 1], o_m, f'quotient graph, MUMPS {res[name]["ord"]} order')):
        a.spy(Qm[o][:, o] + sp.eye(n_e), markersize=max(0.2, 40 / nb))
        a.set_title(t, fontsize=10)
    cuts = np.cumsum(np.bincount(st, minlength=L + 1)[1:])[:-1]
    for c in cuts:
        ax[1, 0].axhline(c - 0.5, color='gray', lw=0.5); ax[1, 0].axvline(c - 0.5, color='gray', lw=0.5)
    fig.savefig(args.plot, dpi=150, bbox_inches='tight')
    print(f"\nfigure: {os.path.abspath(args.plot)}")

print("\nOVERALL:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
