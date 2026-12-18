"""
cstar_distribution.py - Aim 2's central deliverable: c* as a DISTRIBUTION.

For every cell i in turn, a single CSC cell is seeded in otherwise healthy
(DIFF, junction-competent) tissue and c is scanned upward. The smallest c at
which that cell is corrected is cell i's own critical coupling c*_i. Measured,
not derived.

Run under both coupling forms:
  degree  drive_G = (1-c) * rule_G + c * g_i / k_i      (fraction of perimeter)
  fixed   drive_G = (1-c) * rule_G + c * g_i / k_ref    (absolute conductance)

Analytic expectation for a lone CSC cell (rule_G = 0) in open tissue, g_i = k_i:
  degree  c*_i = 0.5                 for every cell, whatever its degree
  fixed   c*_i = k_ref / (2 * k_i)   so the degree distribution maps straight
                                     onto a distribution of critical couplings
"""
import numpy as np, pandas as pd
import contact_graph as cg

SIDE, N = 30.0, 900
CS = np.round(np.arange(0.20, 1.0001, 0.005), 4)


def cstar_per_cell(A, pos, norm, k_ref):
    out = np.full(A.shape[0], np.nan)
    for i in range(A.shape[0]):
        for c in CS:
            t = cg.Tissue(A, c=float(c), pos=pos, norm=norm, k_ref=k_ref)
            t.seed_indices([i])
            t.run(np.random.default_rng(7))
            if t.csc_field()[i] == 0:
                out[i] = c
                break
    return out


rng = np.random.default_rng(20261203)
pts = rng.random((N, 2)) * SIDE
geos = {"moore8": cg.torus_moore8(30),
        "delaunay_0.0": (cg.delaunay_graph(pts, side=SIDE), pts)}

rows = []
for nm, (A, pos) in geos.items():
    k = np.asarray(A.sum(1)).ravel()
    kref = float(k.mean())
    for norm in ("degree", "fixed"):
        cs = cstar_per_cell(A, pos, norm, kref)
        for i in range(A.shape[0]):
            rows.append(dict(geometry=nm, norm=norm, cell=i, k=int(k[i]),
                             k_ref=kref, cstar=cs[i]))
        v = cs[~np.isnan(cs)]
        print("%-14s %-7s k_ref=%.2f  n=%d  c* min=%.3f med=%.3f max=%.3f  distinct=%d  uncorrectable=%d"
              % (nm, norm, kref, len(v), v.min(), np.median(v), v.max(),
                 len(np.unique(np.round(v, 3))), int(np.isnan(cs).sum())), flush=True)

df = pd.DataFrame(rows)
df.to_csv("../results_cstar_percell.csv", index=False)

print("\nc* by degree (fixed norm, delaunay):  analytic k_ref/(2k)")
sub = df[(df.geometry == "delaunay_0.0") & (df.norm == "fixed")]
for kk, s in sub.groupby("k"):
    print("   k=%-3d n=%-4d measured c*=%.4f   analytic=%.4f" %
          (kk, len(s), s.cstar.mean(), s.k_ref.iloc[0] / (2 * kk)))
