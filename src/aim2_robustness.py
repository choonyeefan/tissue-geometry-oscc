"""
aim2_robustness.py - the two robustness claims the Existence paper actually stakes.

v28 Interpretation-and-scope says c* itself is form-dependent, and that what is
robust is: (i) the existence of a sharp threshold, (ii) the ORDERING of
thresholds with seed density and cluster compactness, and (iii) the behaviour
of MORAN'S I across the transition. (i) is already tested. This script tests
(ii) and (iii) on the contact graph.

Cluster statistics on the lattice use periodic 4-connectivity, matching
gjic_lattice.clusters and therefore the published numbers; the contact-graph
geometries necessarily use their own adjacency, which is noted where compared.
"""
import numpy as np, pandas as pd
import contact_graph as cg, gjic_lattice as gl

SIDE, N, REPS = 30.0, 900, 20
rng0 = np.random.default_rng(20261203)


def geos():
    g = {}
    A, p = cg.torus_moore8(30); g["moore8"] = [(A, p)] * REPS
    A, p = cg.tri6_torus(30);   g["tri6"]   = [(A, p)] * REPS
    sp_ = SIDE / np.sqrt(N)
    for eta in (0.0, 0.8):
        g["delaunay_%.1f" % eta] = [
            (lambda pts: (cg.delaunay_graph(pts, side=SIDE), pts))(
                rng0.random((N, 2)) * SIDE if eta == 0
                else cg.matern_points(N, SIDE, eta * sp_, rng0))
            for _ in range(REPS)]
    return g


G = geos()

# ---- (iii) Moran's I across the transition, 20% seed
cs = np.round(np.arange(0.0, 1.0001, 0.025), 4)
rows = []
for nm, reps in G.items():
    for rep, (A, pos) in enumerate(reps):
        mask = np.random.default_rng(1000 + rep).random(A.shape[0]) < 0.20
        for c in cs:
            t = cg.Tissue(A, c=float(c), pos=pos).seed_indices(np.nonzero(mask)[0])
            t.run(np.random.default_rng(50000 + rep))
            f = t.csc_field()
            mi = cg.morans_i(f, A)
            st = cg.cluster_stats(f, A)
            d = dict(geometry=nm, rep=rep, c=float(c), csc=float(f.mean()),
                     morans_i=mi, **st)
            if nm == "moore8":          # published convention: 4-connectivity
                fld = f.reshape(30, 30)
                d["morans_i_pub"] = gl.morans_i(fld)
                sz = gl.clusters(fld)
                d["n_clusters_pub"] = len(sz)
                d["mean_cluster_pub"] = float(np.mean(sz)) if sz else 0.0
            rows.append(d)
mi = pd.DataFrame(rows); mi.to_csv("../results_morans.csv", index=False)

# ---- (ii) threshold ordering with seed density
rows = []
cs2 = np.round(np.arange(0.40, 0.9501, 0.0125), 4)
for nm, reps in G.items():
    for p in (0.05, 0.10, 0.20, 0.30, 0.50):
        for rep, (A, pos) in enumerate(reps[:12]):
            mask = np.random.default_rng(7000 + rep * 13 + int(p * 100)).random(A.shape[0]) < p
            for c in cs2:
                t = cg.Tissue(A, c=float(c), pos=pos).seed_indices(np.nonzero(mask)[0])
                t.run(np.random.default_rng(50000 + rep))
                rows.append(dict(geometry=nm, seed=p, rep=rep, c=float(c),
                                 seeded=float(mask.mean()),
                                 csc=float(t.csc_field().mean())))
bd = pd.DataFrame(rows); bd.to_csv("../results_burden.csv", index=False)
print("written", len(mi), len(bd))
