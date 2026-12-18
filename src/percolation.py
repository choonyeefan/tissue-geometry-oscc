"""
percolation.py - Aim 3. Is junctional rescue a percolation problem?

Two numbers per geometry, computed independently and then compared:

  p_c    site-percolation threshold of the contact graph, from the peak of the
         percolation susceptibility chi = sum_{s != s_max} s^2 / sum_{s != s_max} s
         over random site occupation. A purely STRUCTURAL quantity: no model
         dynamics enter it at all.

  p_surv the seed density above which a well-mixed CSC population survives
         maximal coupling, from the model. A purely DYNAMICAL quantity.

The handover's Aim 3 asserts these should be the same number. They are
measured separately here so that the comparison is a test rather than a
construction.
"""
import numpy as np, pandas as pd
import contact_graph as cg

SIDE, N = 30.0, 900
rng0 = np.random.default_rng(20261203)


def geos(n_rep=8):
    g = {}
    A, p = cg.torus_moore8(30); g["moore8"] = [(A, p)] * n_rep
    A, p = cg.tri6_torus(30);   g["tri6"]   = [(A, p)] * n_rep
    sp_ = SIDE / np.sqrt(N)
    for eta in (0.0, 0.8):
        g["delaunay_%.1f" % eta] = [
            (lambda pts: (cg.delaunay_graph(pts, side=SIDE), pts))(
                rng0.random((N, 2)) * SIDE if eta == 0
                else cg.matern_points(N, SIDE, eta * sp_, rng0))
            for _ in range(n_rep)]
    return g


def susceptibility(A, p, rng, n_draw=60):
    chis, gmax = [], []
    n = A.shape[0]
    for _ in range(n_draw):
        occ = (rng.random(n) < p).astype(np.int8)
        sz = np.array(cg.cluster_sizes(occ, A), float)
        if sz.size == 0:
            chis.append(0.0); gmax.append(0.0); continue
        big = sz.max(); rest = np.delete(sz, np.argmax(sz))
        chis.append(float((rest ** 2).sum() / rest.sum()) if rest.sum() > 0 else 0.0)
        gmax.append(float(big / n))
    return float(np.mean(chis)), float(np.mean(gmax))


G = geos()
ps = np.round(np.arange(0.20, 0.801, 0.01), 3)
rows = []
for nm, reps in G.items():
    A = reps[0][0]
    rng = np.random.default_rng(99)
    for p in ps:
        chi, gm = susceptibility(A, float(p), rng)
        rows.append(dict(geometry=nm, p=float(p), chi=chi, gmax=gm))
perc = pd.DataFrame(rows); perc.to_csv("../results_percolation.csv", index=False)

print("structural site-percolation threshold (peak of susceptibility)")
pc = {}
for nm, s in perc.groupby("geometry"):
    s = s.sort_values("p")
    i = int(np.argmax(s.chi.values))
    # parabolic refinement on the three points around the peak
    if 0 < i < len(s) - 1:
        y0, y1, y2 = s.chi.values[i-1:i+2]; x1 = s.p.values[i]
        d = (y0 - 2*y1 + y2)
        shift = 0.5 * (y0 - y2) / d * 0.01 if d != 0 else 0.0
        pc[nm] = x1 + shift
    else:
        pc[nm] = s.p.values[i]
    print("   %-14s p_c = %.3f" % (nm, pc[nm]))
print("   literature reference: square-lattice Moore-8 site p_c ~ 0.407,"
      " triangular site p_c = 0.500, Voronoi/Delaunay site p_c ~ 0.500")

# ------------------------------------------------- dynamical survival threshold
print("\ndynamical survival threshold (well-mixed seed, degree norm)")
rows = []
seeds = np.round(np.arange(0.05, 0.701, 0.025), 3)
for nm, reps in G.items():
    for c in (0.70, 1.00):
        for rep, (A, pos) in enumerate(reps[:6]):
            kref = float(np.asarray(A.sum(1)).ravel().mean())
            for p in seeds:
                mask = np.random.default_rng(3000 + rep * 97 + int(p * 1000)).random(A.shape[0]) < p
                t = cg.Tissue(A, c=c, pos=pos, norm="degree", k_ref=kref)
                t.seed_indices(np.nonzero(mask)[0]); t.run(np.random.default_rng(11))
                rows.append(dict(geometry=nm, c=c, rep=rep, p=float(p),
                                 seeded=float(mask.mean()),
                                 final=float(t.csc_field().mean())))
sv = pd.DataFrame(rows); sv.to_csv("../results_survival.csv", index=False)
mm = sv.groupby(["geometry", "c", "p"]).final.mean().reset_index()

print("%-14s %-6s %-12s %-12s %-10s" % ("geometry", "c", "p_surv(>1%)", "p_surv(>50%)", "p_c struct"))
for (nm, c), s in mm.groupby(["geometry", "c"]):
    s = s.sort_values("p")
    def cross(frac):
        for i in range(len(s) - 1):
            a, b = s.final.values[i], s.final.values[i + 1]
            pa, pb = s.p.values[i], s.p.values[i + 1]
            ta, tb = frac * pa, frac * pb
            if a < ta and b >= tb:
                return float(pa + (pb - pa) * 0.5)
        return np.nan
    print("%-14s %-6.2f %-12.3f %-12.3f %-10.3f" % (nm, c, cross(0.01), cross(0.50), pc[nm]))
