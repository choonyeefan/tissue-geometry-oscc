"""fss.py - finite-size calibration of the susceptibility-peak estimator.

The triangular lattice has an EXACT site-percolation threshold of 1/2, so it
calibrates the estimator directly; the Moore-8 lattice has a well-established
literature value near 0.407. Both are run at increasing L to show the
estimator converging, before it is trusted on the Delaunay graphs.
"""
import numpy as np, pandas as pd
import contact_graph as cg


def peak_pc(A, ps, rng, n_draw=120):
    chi = []
    n = A.shape[0]
    for p in ps:
        v = []
        for _ in range(n_draw):
            occ = (rng.random(n) < p).astype(np.int8)
            sz = np.array(cg.cluster_sizes(occ, A), float)
            if sz.size <= 1:
                v.append(0.0); continue
            rest = np.delete(sz, np.argmax(sz))
            v.append(float((rest ** 2).sum() / rest.sum()) if rest.sum() > 0 else 0.0)
        chi.append(np.mean(v))
    chi = np.array(chi); i = int(np.argmax(chi))
    if 0 < i < len(ps) - 1:
        y0, y1, y2 = chi[i-1:i+2]; d = y0 - 2*y1 + y2
        step = ps[1] - ps[0]
        return float(ps[i] + (0.5 * (y0 - y2) / d * step if d != 0 else 0.0))
    return float(ps[i])


ps = np.round(np.arange(0.30, 0.6501, 0.01), 3)
rows = []
print("%-14s %-7s %-8s %-9s" % ("geometry", "L", "N", "p_c est"))
for L in (30, 50, 80, 120):
    rng = np.random.default_rng(4242)
    for nm, (A, _) in [("tri6", cg.tri6_torus(L)), ("moore8", cg.torus_moore8(L))]:
        pc = peak_pc(A, ps, rng, n_draw=80 if L < 80 else 40)
        rows.append(dict(geometry=nm, L=L, N=L*L, pc=pc))
        print("%-14s %-7d %-8d %-9.4f" % (nm, L, L*L, pc), flush=True)

print("\nexact / literature:  tri6 = 0.5000 (exact)    moore8 ~ 0.407")

# Delaunay at matched sizes
SIDE0 = 30.0
rows2 = []
print("\n%-14s %-7s %-8s %-9s" % ("geometry", "n", "side", "p_c est"))
for n in (900, 2500, 6400):
    side = SIDE0 * np.sqrt(n / 900)
    rng = np.random.default_rng(777)
    for eta, lab in ((0.0, "delaunay_0.0"), (0.8, "delaunay_0.8")):
        sp_ = side / np.sqrt(n)
        pts = rng.random((n, 2)) * side if eta == 0 else cg.matern_points(n, side, eta * sp_, rng)
        A = cg.delaunay_graph(pts, side=side)
        pc = peak_pc(A, ps, rng, n_draw=80 if n < 6400 else 40)
        rows2.append(dict(geometry=lab, n=len(pts), side=side, pc=pc))
        print("%-14s %-7d %-8.1f %-9.4f" % (lab, len(pts), side, pc), flush=True)
pd.DataFrame(rows + rows2).to_csv("../results_fss.csv", index=False)
