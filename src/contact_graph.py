"""
contact_graph.py - the GJIC-coupled tissue of `gjic_lattice` lifted off the
regular lattice and onto an arbitrary contact graph.

Provenance
----------
The ten cell-autonomous node rules are NOT reimplemented here. `Tissue`
borrows `_autonomous` and `_v` directly off `gjic_lattice.Lattice` as unbound
methods; both are written with ellipsis indexing (`S[..., 0]`) and are
therefore shape-agnostic, so they operate on a flat (N, 10) cell array exactly
as they do on an (L, L, 10) lattice array. Any future edit to the published
rules propagates here automatically and a silent divergence is impossible.

What IS new, and what the parity gate in `check_lattice_parity` tests:

1. Neighbourhood sums. The lattice's `_nsum` (eight periodic `np.roll`s) is
   replaced by multiplication with a sparse adjacency matrix A. On a periodic
   Moore-8 torus graph the two are identical operators.

2. Degree normalisation. The lattice GJIC arm is c * (g_i / 8), with 8 the
   universal Moore degree. Here it is c * (g_i / k_i), each cell normalised by
   its OWN degree. This keeps the junctional drive in [0, c] exactly as on the
   lattice, so c* = 0.5 remains the analytic prediction for any REGULAR graph
   and every departure from it is attributable to the degree distribution
   rather than to a change of scale. On a Moore-8 torus k_i == 8 for all i and
   the two forms coincide identically.

3. Update scheme. Per-cell random-asynchronous, vectorised over a flat cell
   axis instead of two lattice axes; otherwise the identical procedure (every
   cell with at least one changing node flips exactly one such node, chosen
   uniformly; relaxation halts at a tissue fixed point).

Only the graded coupling form is implemented. The probabilistic-majority form
is degenerate (it rescales relaxation rate without moving the attractor set)
and is deliberately absent.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.spatial import Delaunay, cKDTree

import gjic_lattice as gl
import convergence_model as cm

NODES = cm.NODES
IDX = cm.IDX
NN = len(NODES)

DIFF_STATE = gl.DIFF_STATE
DIFF_DEPOL_STATE = gl.DIFF_DEPOL_STATE
CSC_STATE = gl.CSC_STATE


# ------------------------------------------------------------------ geometry
def torus_moore8(L):
    """Periodic L x L Moore-8 lattice as a contact graph.

    Cell (i, j) maps to index i * L + j. Returns (A, pos) with A the symmetric
    binary adjacency in CSR form and pos the (N, 2) integer cell centres. Every
    degree is exactly 8, which is what makes this the validation geometry.
    """
    idx = np.arange(L * L)
    i, j = idx // L, idx % L
    rows, cols = [], []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            rows.append(idx)
            cols.append(((i + di) % L) * L + ((j + dj) % L))
    A = sp.csr_matrix(
        (np.ones(len(rows) * L * L, np.int8), (np.concatenate(rows), np.concatenate(cols))),
        shape=(L * L, L * L))
    A.data[:] = 1
    pos = np.column_stack([i, j]).astype(float)
    return A, pos


def tri6_torus(L):
    """Periodic triangular lattice - every degree exactly 6.

    The control geometry for Aim 2. It shares the Delaunay mean degree of 6
    but has no degree variability at all, so comparing Moore-8 / tri-6 /
    Delaunay separates a change in MEAN degree from the arrival of a degree
    DISTRIBUTION. Neighbours of (i, j) are the four axial moves plus the two
    diagonal moves of a rhombic (60-degree) unit cell.
    """
    idx = np.arange(L * L)
    i, j = idx // L, idx % L
    offs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, -1), (-1, 1)]
    rows, cols = [], []
    for di, dj in offs:
        rows.append(idx)
        cols.append(((i + di) % L) * L + ((j + dj) % L))
    A = sp.csr_matrix(
        (np.ones(len(offs) * L * L, np.int8),
         (np.concatenate(rows), np.concatenate(cols))), shape=(L * L, L * L))
    A.data[:] = 1
    # rhombic embedding, so that Euclidean distance matches graph locality
    pos = np.column_stack([j + 0.5 * i, i * np.sqrt(3) / 2]).astype(float)
    return A, pos


def matern_points(n_target, side, hardcore_r, rng, max_tries=200):
    """Matern type-II hard-core point process in a periodic square of edge
    `side`, thinned so that no two retained points lie closer than
    `hardcore_r`. Nuclei cannot interpenetrate, so a hard-core process is the
    minimal realistic departure from a Poisson field.

    Points are generated and dart-thrown until `n_target` are placed or the
    attempt budget is spent; the realised count is returned with the points.
    """
    pts = np.empty((0, 2))
    tree = None
    for _ in range(max_tries):
        need = n_target - len(pts)
        if need <= 0:
            break
        cand = rng.random((max(need * 8, 64), 2)) * side
        for p in cand:
            if len(pts) >= n_target:
                break
            if len(pts) == 0:
                pts = p[None, :]
                continue
            d = _periodic_dist(pts, p, side)
            if d.min() >= hardcore_r:
                pts = np.vstack([pts, p])
    return pts


def _periodic_dist(pts, p, side):
    d = np.abs(pts - p)
    d = np.minimum(d, side - d)
    return np.hypot(d[:, 0], d[:, 1])


def delaunay_graph(pts, side=None, max_edge=None):
    """Contact graph from Delaunay neighbours of nuclei positions.

    Two cells are apposed - and so capable of forming a junctional plaque -
    if their Voronoi domains share a face, which is exactly Delaunay
    adjacency. With `side` given the triangulation is computed on a 3x3
    periodic tiling and folded back, so the graph has no boundary and is
    comparable to the periodic lattice. `max_edge` optionally drops
    implausibly long contacts (Delaunay connects across sparse regions).
    """
    n = len(pts)
    if side is None:
        tri = Delaunay(pts)
        e = _tri_edges(tri.simplices)
        rows, cols = e[:, 0], e[:, 1]
    else:
        shifts = np.array([(a * side, b * side) for a in (-1, 0, 1) for b in (-1, 0, 1)])
        tiled = np.vstack([pts + s for s in shifts])
        owner = np.tile(np.arange(n), len(shifts))
        tri = Delaunay(tiled)
        e = _tri_edges(tri.simplices)
        # keep an edge if at least one endpoint is in the central copy
        central = (e >= 4 * n) & (e < 5 * n)
        keep = central.any(axis=1)
        e = e[keep]
        rows, cols = owner[e[:, 0]], owner[e[:, 1]]
        good = rows != cols
        rows, cols = rows[good], cols[good]

    if max_edge is not None:
        d = pts[rows] - pts[cols]
        if side is not None:
            d = np.minimum(np.abs(d), side - np.abs(d))
        good = np.hypot(d[:, 0], d[:, 1]) <= max_edge
        rows, cols = rows[good], cols[good]

    A = sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.int8)      # symmetrise, de-duplicate
    A.setdiag(0)
    A.eliminate_zeros()
    return A.tocsr()


def _tri_edges(simplices):
    e = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]])
    return e


# -------------------------------------------------------------------- tissue
class Tissue:
    """N cells of the validated single-cell model on an arbitrary contact
    graph, GJIC-coupled with degree-normalised junctional drive.

    Parameters
    ----------
    A : scipy.sparse matrix   symmetric binary adjacency, shape (N, N)
    c : float                 junctional coupling strength in [0, 1]
    stiff, are, fat1          exogenous inputs, uniform across the tissue
    clamp : dict              nodes held fixed tissue-wide (therapy)
    ko : set                  regulatory edges disabled tissue-wide
    pos : (N, 2) or None      cell centres, for seeding compact foci and plots
    """

    # --- borrowed verbatim from the verified lattice implementation ---------
    _v = gl.Lattice._v
    _autonomous = gl.Lattice._autonomous

    def __init__(self, A, c=0.0, stiff=0, are=0, fat1=1, clamp=None, ko=(), pos=None,
                 norm="degree", k_ref=None):
        self.A = sp.csr_matrix(A).astype(np.int16)
        self.N = self.A.shape[0]
        self.c = float(c)
        self.stiff, self.are, self.fat1 = int(stiff), int(are), int(fat1)
        self.piezo = int(stiff)
        self.clamp = dict(clamp or {})
        self.ko = set(ko)
        self.pos = None if pos is None else np.asarray(pos, float)
        self.k = np.asarray(self.A.sum(axis=1)).ravel().astype(np.float64)
        if norm not in ("degree", "fixed"):
            raise ValueError("norm must be 'degree' or 'fixed'")
        self.norm = norm
        # 'fixed' divides every cell's open-neighbour COUNT by one tissue-wide
        # constant instead of by its own degree, i.e. junctional drive tracks
        # absolute transjunctional conductance rather than the fraction of the
        # cell's perimeter that is coupled. On a regular graph k_i == k_ref and
        # the two forms are the SAME OPERATOR; only a degree distribution
        # separates them.
        self.k_ref = float(k_ref) if k_ref is not None else float(self.k.mean())
        self.S = np.zeros((self.N, NN), dtype=np.int8)

    def _nsum(self, a):
        return self.A @ a.astype(np.int32)

    # ------------------------------------------------------------- coupling
    def _junctional(self, node):
        rule = self._autonomous(node)
        c = self.c
        if c <= 0.0 or node not in ("Vmem", "GJIC"):
            return rule
        GJIC = self.S[:, 1]
        g = self._nsum(GJIC).astype(np.float64)
        k = self.k

        if node == "GJIC":
            if self.norm == "degree":
                frac = np.divide(g, k, out=np.zeros_like(g), where=k > 0)
            else:
                frac = g / self.k_ref
            drive = (1.0 - c) * rule + c * frac
            return (drive > 0.5).astype(np.int8)

        # node == "Vmem": electrotonic arm, gated on own junctions being open
        Vmem = self.S[:, 0]
        vsum = self._nsum(Vmem * GJIC).astype(np.float64)
        elig = (GJIC == 1) & (g >= 1)
        vneigh = np.divide(vsum, g, out=np.zeros_like(vsum), where=g > 0)
        drive = (1.0 - c) * rule + c * vneigh
        coupled = (drive > 0.5).astype(np.int8)
        return np.where(elig, coupled, rule).astype(np.int8)

    def targets(self):
        out = np.empty_like(self.S)
        for i, n in enumerate(NODES):
            out[:, i] = self.clamp[n] if n in self.clamp else self._junctional(n)
        return out

    # -------------------------------------------------------------- dynamics
    def run(self, rng, max_micro=3000):
        """Per-cell random-asynchronous relaxation to a tissue fixed point."""
        for step in range(1, max_micro + 1):
            T = self.targets()
            chg = (T != self.S)
            k = chg.sum(axis=1)
            if not k.any():
                return step - 1
            r = rng.random(self.S.shape) * chg
            pick = np.argmax(r, axis=1)
            ii = np.nonzero(k > 0)[0]
            nn = pick[ii]
            self.S[ii, nn] = T[ii, nn]
        return max_micro

    # ---------------------------------------------------- initial conditions
    def seed_mixture(self, p_csc, rng):
        mask = rng.random(self.N) < p_csc
        self.S = np.where(mask[:, None],
                          np.array(CSC_STATE, np.int8),
                          np.array(DIFF_STATE, np.int8)).astype(np.int8)
        return self

    def seed_indices(self, idx):
        """DIFF tissue with the given cell indices set to the CSC attractor."""
        self.S = np.tile(np.array(DIFF_STATE, np.int8), (self.N, 1))
        self.S[np.asarray(idx, int), :] = np.array(CSC_STATE, np.int8)
        return self

    def seed_compact(self, m, centre=None, side=None):
        """A compact focus of the m cells nearest a centre point - the
        irregular-graph counterpart of the lattice's square block.

        `side` must be given whenever the graph is periodic, so that distance
        is measured on the torus. Without it a focus centred near the edge of
        the coordinate box is clipped by a boundary the graph does not have,
        and its retention under coupling changes with where it was centred.

        Ties at the cut distance are broken by cell index. On a regular lattice
        six to eight cells sit at exactly the cut distance for several m, so an
        unstable sort would make the focus - and the result - depend on the
        numpy build.
        """
        if self.pos is None:
            raise ValueError("positions required for a compact seed")
        if centre is None:
            centre = self.pos.mean(axis=0)
        d = self.pos - np.asarray(centre, float)
        if side is not None:
            d = np.minimum(np.abs(d), side - np.abs(d))
        order = np.argsort(np.hypot(d[:, 0], d[:, 1]), kind="stable")
        return self.seed_indices(order[:m])

    # ----------------------------------------------------------- observables
    def phenotype_field(self):
        yap, sox2 = self.S[:, IDX["YAP"]], self.S[:, IDX["SOX2"]]
        out = np.full(self.N, 2, dtype=np.int8)
        out[yap == 0] = 0
        out[(yap == 1) & (sox2 == 1)] = 1
        return out

    def csc_field(self):
        return (self.phenotype_field() == 1).astype(np.int8)

    def junction_competent_subgraph(self):
        """Adjacency of the subgraph induced on cells with GJIC = 1.

        This is the object Aim 3 percolates on: rescue can only travel along
        edges whose BOTH endpoints present open junctions.
        """
        open_ = (self.S[:, IDX["GJIC"]] == 1)
        D = sp.diags(open_.astype(np.int8))
        return (D @ self.A @ D).tocsr(), open_


# ------------------------------------------------- graph-aware spatial stats
def morans_i(z, A):
    """Global Moran's I with the contact graph as the weight matrix.

    Reduces to `gjic_lattice.morans_i` when A is the periodic Moore-8
    adjacency, since W = sum(A) = 8N there.
    """
    z = np.asarray(z, np.float64)
    n = z.size
    zc = z - z.mean()
    denom = (zc ** 2).sum()
    if denom <= 0:
        return np.nan
    num = float(zc @ (A @ zc))
    W = float(A.sum())
    return (n / W) * num / denom


def cluster_sizes(field, A):
    """Connected-component sizes of the 1-cells of `field` on graph A."""
    sel = np.nonzero(field == 1)[0]
    if sel.size == 0:
        return []
    sub = A[sel][:, sel]
    ncomp, lab = csgraph.connected_components(sub, directed=False)
    return list(np.bincount(lab, minlength=ncomp))


def cluster_stats(field, A):
    sz = cluster_sizes(field, A)
    if not sz:
        return dict(n_clusters=0, mean_cluster=0.0, max_cluster=0)
    return dict(n_clusters=len(sz), mean_cluster=float(np.mean(sz)),
                max_cluster=int(max(sz)))
