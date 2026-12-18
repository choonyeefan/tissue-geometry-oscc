"""
aim3_percolation.py

(a) Tissue-level clearance under both coupling forms, all geometries.
(b) Geometric escape recast: retention of a compact focus against its
    surface-to-volume ratio ON THE CONTACT GRAPH, which is the handover's
    reformulation of the lattice block result.

Surface-to-volume for a seeded cell set C is measured two ways:
    S_cell = |{i in C : i has a neighbour outside C}| / |C|
    S_edge = (edges leaving C) / (total edge-ends of C)
S_edge is the one with a mechanistic reading: it is the fraction of a focus's
junctional perimeter that abuts correctable tissue.
"""
import numpy as np, pandas as pd
import contact_graph as cg

SIDE, N = 30.0, 900
rng0 = np.random.default_rng(20261203)


def make_geos(n_rep=12):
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


def sv_ratios(A, idx):
    mask = np.zeros(A.shape[0], bool); mask[idx] = True
    sub = A[idx][:, :]
    ends = np.asarray(A[idx].sum(1)).ravel()
    inside = np.asarray(A[idx][:, idx].sum(1)).ravel()
    leaving = ends - inside
    s_cell = float((leaving > 0).mean())
    s_edge = float(leaving.sum() / max(ends.sum(), 1))
    return s_cell, s_edge


geos = make_geos()

# ---------------------------------------------------------------- (a) sweep
cs = np.round(np.arange(0.20, 1.0001, 0.02), 4)
rows = []
for nm, reps in geos.items():
    for rep, (A, pos) in enumerate(reps):
        kref = float(np.asarray(A.sum(1)).ravel().mean())
        mask = np.random.default_rng(1000 + rep).random(A.shape[0]) < 0.20
        for norm in ("degree", "fixed"):
            for c in cs:
                t = cg.Tissue(A, c=float(c), pos=pos, norm=norm, k_ref=kref)
                t.seed_indices(np.nonzero(mask)[0]); t.run(np.random.default_rng(50000 + rep))
                rows.append(dict(geometry=nm, norm=norm, rep=rep, c=float(c),
                                 csc=float(t.csc_field().mean())))
sw = pd.DataFrame(rows); sw.to_csv("../results_aim3_sweep.csv", index=False)
m = sw.groupby(["geometry", "norm", "c"]).csc.mean().reset_index()
print("clearance onset and completion (mean over reps, 20% seed)")
print("%-14s %-7s %-10s %-10s %-10s" % ("geometry", "norm", "c onset", "c 50%", "c 99% clr"))
for (nm, nr), s in m.groupby(["geometry", "norm"]):
    s = s.sort_values("c"); y = s.csc.values; x = s.c.values; b = y[0]
    on = x[np.argmax(y < b - 1e-9)] if (y < b - 1e-9).any() else np.nan
    f = lambda lv: np.interp(-lv, -y[::-1] * 0 - y[::-1], x[::-1]) if False else np.nan
    c50 = np.nan; c99 = np.nan
    for i in range(len(x) - 1):
        if y[i] >= 0.5 * b >= y[i + 1] and np.isnan(c50):
            c50 = x[i] + (x[i+1]-x[i]) * (y[i]-0.5*b) / max(y[i]-y[i+1], 1e-12)
        if y[i] >= 0.01 * b >= y[i + 1] and np.isnan(c99):
            c99 = x[i] + (x[i+1]-x[i]) * (y[i]-0.01*b) / max(y[i]-y[i+1], 1e-12)
    print("%-14s %-7s %-10.3f %-10.3f %-10.3f" % (nm, nr, on, c50, c99))

# -------------------------------------------------- (b) compact-focus escape
sizes = [1, 2, 4, 6, 9, 12, 16, 25, 36, 49, 64, 81, 100, 144, 196]
rows = []
for nm, reps in geos.items():
    for rep, (A, pos) in enumerate(reps[:6]):
        kref = float(np.asarray(A.sum(1)).ravel().mean())
        for m_ in sizes:
            t0 = cg.Tissue(A, c=1.0, pos=pos, norm="degree", k_ref=kref)
            ctr = pos[np.random.default_rng(900 + rep).integers(len(pos))]
            # every geometry here is periodic, so every focus is measured on
            # the torus; passing side only for the Delaunay graphs left lattice
            # foci clipped at the coordinate-box edge
            t0.seed_compact(m_, centre=ctr, side=SIDE)
            idx = np.nonzero(t0.csc_field())[0]
            s_cell, s_edge = sv_ratios(A, idx)
            for norm in ("degree", "fixed"):
                t = cg.Tissue(A, c=1.0, pos=pos, norm=norm, k_ref=kref)
                t.seed_indices(idx); t.run(np.random.default_rng(13))
                rows.append(dict(geometry=nm, norm=norm, rep=rep, m=m_,
                                 s_cell=s_cell, s_edge=s_edge,
                                 retained=int(t.csc_field().sum()),
                                 retained_frac=t.csc_field().sum() / len(idx)))
esc = pd.DataFrame(rows); esc.to_csv("../results_aim3_escape.csv", index=False)
print("\ngeometric escape at c = 1.00, degree norm (mean over 6 replicate tissues)")
print("%-6s %-9s %-9s %-9s %-9s" % ("m", "moore8", "tri6", "del_0.8", "del_0.0"))
piv = esc[esc.norm == "degree"].pivot_table(index="m", columns="geometry", values="retained_frac")
for m_ in sizes:
    r = piv.loc[m_]
    print("%-6d %-9.3f %-9.3f %-9.3f %-9.3f" % (m_, r["moore8"], r["tri6"],
                                                r["delaunay_0.8"], r["delaunay_0.0"]))
