"""sharpness.py - (i) locate c* to 1e-3, (ii) grid-independent sharpness.

max|d(csc)/dc| from np.gradient depends on the c-grid, so it is not a safe
cross-geometry statistic. A four-parameter logistic is fitted to each mean
clearance curve instead and the scale parameter w (the 1/e width of the
transition) is reported; larger w = less sharp.
"""
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
import contact_graph as cg

SIDE, N, P_SEED, REPS = 30.0, 900, 0.20, 24


def geometries(rng):
    out = {}
    A, p = cg.torus_moore8(30); out["moore8"] = [(A, p)] * REPS
    A, p = cg.tri6_torus(30);   out["tri6"]   = [(A, p)] * REPS
    sp_ = SIDE / np.sqrt(N)
    for eta in (0.0, 0.4, 0.8):
        out["delaunay_%.1f" % eta] = [
            (lambda pts: (cg.delaunay_graph(pts, side=SIDE), pts))(
                rng.random((N, 2)) * SIDE if eta == 0 else cg.matern_points(N, SIDE, eta * sp_, rng))
            for _ in range(REPS)]
    return out


def run_grid(geos, cs):
    rows = []
    for name, reps in geos.items():
        for rep, (A, pos) in enumerate(reps):
            mask = np.random.default_rng(1000 + rep).random(A.shape[0]) < P_SEED
            for c in cs:
                t = cg.Tissue(A, c=float(c), pos=pos).seed_indices(np.nonzero(mask)[0])
                t.run(np.random.default_rng(50000 + rep))
                rows.append((name, rep, float(c), float(t.csc_field().mean())))
    return pd.DataFrame(rows, columns=["geometry", "rep", "c", "csc"])


rng = np.random.default_rng(20261203)
geos = geometries(rng)

# ---- (i) exact threshold: is there ANY clearance at or below c = 0.5?
fine = np.round(np.concatenate([np.arange(0.490, 0.5001, 0.001),
                                np.arange(0.501, 0.5101, 0.001)]), 4)
d = run_grid(geos, fine)
m = d.groupby(["geometry", "c"]).csc.mean().reset_index()
print("clearance onset (mean CSC fraction; seeded = %.4f)" % P_SEED)
print("%-14s %-9s %-9s %-9s %-9s" % ("geometry", "c=0.499", "c=0.500", "c=0.501", "c=0.510"))
for nm, s in m.groupby("geometry"):
    g = {round(r.c, 4): r.csc for r in s.itertuples()}
    print("%-14s %-9.5f %-9.5f %-9.5f %-9.5f" % (nm, g[0.499], g[0.5], g[0.501], g[0.51]))

first = []
for nm, s in m.groupby("geometry"):
    s = s.sort_values("c"); base = s[s.c <= 0.5].csc.max()
    below = s[(s.c > 0.5) & (s.csc < base - 1e-12)]
    first.append((nm, float(below.c.min()) if len(below) else np.nan))
print("\nfirst c with any clearance:", {a: b for a, b in first})


# ---- (ii) grid-independent sharpness: logistic scale parameter
def logistic(c, lo, hi, c50, w):
    return lo + (hi - lo) / (1.0 + np.exp((c - c50) / w))


cs = np.round(np.arange(0.45, 0.9501, 0.0125), 4)
d2 = run_grid(geos, cs)
m2 = d2.groupby(["geometry", "c"]).csc.mean().reset_index()
print("\n%-14s %-8s %-8s %-9s %-9s %-10s" % ("geometry", "mean k", "sd k", "c50", "w (1/e)", "10-90 width"))
out = []
for nm, s in m2.groupby("geometry"):
    s = s.sort_values("c"); x, y = s.c.values, s.csc.values
    A = geos[nm][0][0]; k = np.asarray(A.sum(1)).ravel()
    p, _ = curve_fit(logistic, x, y, p0=[0.0, y.max(), 0.6, 0.03], maxfev=40000)
    lo, hi, c50, w = p
    width = 2 * w * np.log(9)          # 10%-90% width of a logistic
    out.append(dict(geometry=nm, mean_k=k.mean(), sd_k=k.std(), c50=c50, w=w, w10_90=width))
    print("%-14s %-8.3f %-8.4f %-9.4f %-9.4f %-10.4f" % (nm, k.mean(), k.std(), c50, w, width))
pd.DataFrame(out).to_csv("../results_sharpness.csv", index=False)
