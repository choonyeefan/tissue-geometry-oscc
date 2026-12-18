"""
sweep_aim2.py - Aim 2. Does the junctional-rescue threshold survive a real
degree distribution, and does it stay sharp?

Five geometries, all N ~ 900, all seeded 20 per cent CSC well-mixed:

  moore8        k = 8 exactly      the published lattice (baseline)
  tri6          k = 6 exactly      regular control: isolates the change in
                                   MEAN degree from the arrival of variability
  delaunay_0.0  <k> = 6, Poisson   maximum degree variability
  delaunay_0.4  <k> = 6
  delaunay_0.8  <k> = 6, hard-core minimum degree variability

Coupling is degree-normalised everywhere (c * g_i / k_i), so the three
Delaunay rows differ from tri6 ONLY in the width of the degree distribution.
Statistics are computed here, not inside the tissue model.
"""
import numpy as np, pandas as pd, time
import contact_graph as cg

SIDE = 30.0
N = 900
P_SEED = 0.20
CS = np.round(np.arange(0.0, 1.0001, 0.0125), 4)
REPS = 40


def build_geometries(rng):
    geos = {}
    A, pos = cg.torus_moore8(30); geos["moore8"] = [(A, pos)] * REPS
    A, pos = cg.tri6_torus(30);   geos["tri6"]   = [(A, pos)] * REPS
    spacing = SIDE / np.sqrt(N)
    for eta in (0.0, 0.4, 0.8):
        reps = []
        for _ in range(REPS):
            r = eta * spacing
            pts = rng.random((N, 2)) * SIDE if r == 0 else cg.matern_points(N, SIDE, r, rng)
            reps.append((cg.delaunay_graph(pts, side=SIDE), pts))
        geos["delaunay_%.1f" % eta] = reps
    return geos


def main():
    rng = np.random.default_rng(20261203)
    geos = build_geometries(rng)
    rows = []
    t0 = time.time()
    for name, reps in geos.items():
        for rep, (A, pos) in enumerate(reps):
            k = np.asarray(A.sum(axis=1)).ravel()
            # one seeding per replicate tissue, reused across all c, so that
            # the c-response is a property of coupling and not of reseeding
            seed_mask = np.random.default_rng(1000 + rep).random(A.shape[0]) < P_SEED
            for c in CS:
                r2 = np.random.default_rng(50000 + rep)
                tis = cg.Tissue(A, c=float(c), pos=pos)
                tis.seed_indices(np.nonzero(seed_mask)[0])
                micro = tis.run(r2)
                f = tis.csc_field()
                st = cg.cluster_stats(f, A)
                rows.append(dict(geometry=name, rep=rep, c=float(c),
                                 N=A.shape[0], mean_k=k.mean(), sd_k=k.std(),
                                 seeded=float(seed_mask.mean()),
                                 csc=float(f.mean()), micro=micro,
                                 morans_i=cg.morans_i(f, A), **st))
        print("%-14s done  %.1fs" % (name, time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("../results_aim2_sweep.csv", index=False)
    print("rows", len(df))


if __name__ == "__main__":
    main()
