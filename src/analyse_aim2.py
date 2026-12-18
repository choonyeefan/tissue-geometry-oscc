"""analyse_aim2.py - threshold location and sharpness, per geometry."""
import numpy as np, pandas as pd

def interp_cross(c, y, level, descending=True):
    """First c at which y crosses `level`, by linear interpolation."""
    for i in range(len(c) - 1):
        a, b = y[i], y[i + 1]
        if (a >= level >= b) if descending else (a <= level <= b):
            if a == b:
                return float(c[i])
            return float(c[i] + (c[i + 1] - c[i]) * (a - level) / (a - b))
    return np.nan

df = pd.read_csv("../results_aim2_sweep.csv")
g = df.groupby(["geometry", "c"]).agg(csc=("csc", "mean"), sd=("csc", "std"),
                                      mk=("mean_k", "mean"), sk=("sd_k", "mean"),
                                      mi=("morans_i", "mean"),
                                      nc=("n_clusters", "mean"),
                                      mc=("mean_cluster", "mean")).reset_index()
rows = []
for name, sub in g.groupby("geometry"):
    sub = sub.sort_values("c")
    c = sub["c"].values; y = sub["csc"].values
    base = y[c <= 0.475].mean()
    flat_sd = y[c <= 0.475].std()
    c90 = interp_cross(c, y, 0.90 * base)
    c50 = interp_cross(c, y, 0.50 * base)
    c10 = interp_cross(c, y, 0.10 * base)
    c01 = interp_cross(c, y, 0.01 * base)
    slope = np.gradient(y, c)
    rows.append(dict(geometry=name, mean_k=sub["mk"].iloc[0], sd_k=sub["sk"].iloc[0],
                     baseline=base, flat_sd=flat_sd,
                     c_onset=float(c[np.argmax(y < base - 3 * max(flat_sd, 1e-9))]) if (y < base - 3*max(flat_sd,1e-9)).any() else np.nan,
                     c90=c90, c50=c50, c10=c10, c99cleared=c01,
                     width_90_10=c10 - c90, max_slope=float(slope.min()),
                     peak_moran=float(sub["mi"].max()),
                     c_peak_moran=float(sub.loc[sub["mi"].idxmax(), "c"])))
res = pd.DataFrame(rows).set_index("geometry").loc[
    ["moore8", "tri6", "delaunay_0.8", "delaunay_0.4", "delaunay_0.0"]]
pd.set_option("display.width", 200, "display.max_columns", 50)
print(res.round(4).to_string())
res.to_csv("../results_aim2_thresholds.csv")
g.to_csv("../results_aim2_curves.csv", index=False)
