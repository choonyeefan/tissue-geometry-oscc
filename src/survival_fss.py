"""survival_fss.py - the DYNAMICAL survival threshold at the same sizes as the
structural p_c, so that the Aim 3 comparison is size-consistent.

Comparing a survival threshold measured at N = 900 against a literature p_c
quoted in the thermodynamic limit would be an apples-to-oranges match, and
could manufacture an agreement that is not there.
"""
import numpy as np, pandas as pd
import contact_graph as cg

seeds = np.round(np.arange(0.20, 0.601, 0.02), 3)
rows = []
print("%-14s %-6s %-7s %-7s %-12s" % ("geometry", "L/n", "N", "c", "p_surv(50%)"))
for L in (30, 50, 80):
    gs = [("tri6", cg.tri6_torus(L)), ("moore8", cg.torus_moore8(L))]
    rng = np.random.default_rng(31337)
    side = 30.0 * L / 30.0
    n = L * L
    pts = rng.random((n, 2)) * side
    gs.append(("delaunay_0.0", (cg.delaunay_graph(pts, side=side), pts)))
    for nm, (A, pos) in gs:
        kref = float(np.asarray(A.sum(1)).ravel().mean())
        for c in (1.00,):
            rec = []
            for p in seeds:
                vals = []
                for rep in range(4):
                    mask = np.random.default_rng(900 + rep * 31 + int(p * 1000)).random(A.shape[0]) < p
                    t = cg.Tissue(A, c=c, pos=pos, norm="degree", k_ref=kref)
                    t.seed_indices(np.nonzero(mask)[0]); t.run(np.random.default_rng(11))
                    vals.append(t.csc_field().mean() / max(mask.mean(), 1e-9))
                rec.append((p, float(np.mean(vals))))
            ps_ = np.array([r[0] for r in rec]); ys = np.array([r[1] for r in rec])
            ps50 = np.nan
            for i in range(len(ps_) - 1):
                if ys[i] < 0.5 <= ys[i + 1]:
                    ps50 = ps_[i] + (ps_[i+1]-ps_[i]) * (0.5-ys[i]) / max(ys[i+1]-ys[i], 1e-12)
                    break
            rows.append(dict(geometry=nm, L=L, N=A.shape[0], c=c, p_surv50=ps50))
            print("%-14s %-6d %-7d %-7.2f %-12.4f" % (nm, L, A.shape[0], c, ps50), flush=True)
pd.DataFrame(rows).to_csv("../results_survival_fss.csv", index=False)
