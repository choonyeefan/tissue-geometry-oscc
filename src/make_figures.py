"""
make_figures.py — Figures 2, 3 and 4 of the combined OSF switch-model manuscript.

Run from this file's directory (src/). Reads ../results/*.csv and writes the
three PNGs to the project root, beside fig_geometry.png.

Figure 4 is drawn from results_aim3_escape.csv as regenerated after two fixes
to how a focus is selected (seed_compact in contact_graph.py, and its call in
aim3_percolation.py):

  1. Distances are measured on the torus. seed_compact() applies the periodic
     minimum image only when `side` is passed, and aim3_percolation.py passes it
     for the Delaunay geometries but not for moore8 or tri6. Lattice foci whose
     centre fell near the box edge were therefore clipped by a boundary the
     graph does not have.
  2. Ties at the cut distance are broken by cell index (kind="stable"). On a
     regular lattice 6 to 8 cells sit at exactly the cut distance for several m,
     and np.argsort defaults to an unstable sort, so which of them entered the
     focus depended on the numpy build.

With both fixed, the lattice outcome at a given m is reproducible. The Delaunay
columns are unchanged: those calls already passed `side`, and random positions
produce no exact ties. parity_gate.py passes unaltered, and its block4 case
independently gives 12 of 16 cells retained.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT = HERE.parent
sys.path.insert(0, str(HERE))
import contact_graph as cg  # noqa: E402

# ----------------------------------------------------------------- house style
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.titlelocation": "left", "axes.titleweight": "regular",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

GEO = {
    "moore8": ("square lattice ($k$ = 8)", "#1A365D"),
    "tri6": ("triangular ($k$ = 6)", "#2B6CB0"),
    "delaunay_0.0": ("Delaunay, $\\eta$ = 0", "#8FB8DE"),
    "delaunay_0.4": ("Delaunay, $\\eta$ = 0.4", "#C05621"),
    "delaunay_0.8": ("Delaunay, $\\eta$ = 0.8", "#E8A87C"),
}
C_REC, C_COL, C_UP, C_DOWN = "#2B6CB0", "#C05621", "#2B6CB0", "#C05621"
META, C_AB, C_DIFF = "#6B7280", "#C05621", "#D8DEE6"


def panel_letter(ax, letter, dx=-0.15, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------- figure 2
def figure2():
    """Fold points and collapse composition against the Hill exponent.

    Methods
    -------
    1. Fixed points of the deposited one-dimensional composition model
       (osf_model_section7.py) with the authors' parameters gamma = 0.95,
       delta = 0.80, theta = 6.0, the influence function made a Hill function
       of exponent n with half-saturation 0.5.
    2. The exact fixed-point curve f = F(e) was inverted analytically and the
       two folds located as interior extrema of F.
    3. a: niche drive at each fold; the shaded span is the range of f over
       which both epithelial states are stable.
    4. b: fraction of the epithelium that has left the differentiated state at
       the collapse fold, 100 * (1 - e*).
    5. The Boolean threshold rule is the n -> infinity limit of the same
       influence function, drawn as asymptotes rather than as a fitted point.
    6. n = 1 (linear influence) has no fold at any f and is noted on the axis.
    """
    co = pd.read_csv(RESULTS / "results_cooperativity_authors_form.csv")
    num = co[co.hill_n.astype(str).str.isdigit()].copy()
    num["n"] = num.hill_n.astype(int)
    num = num[num.n >= 2].sort_values("n")
    step = co[co.hill_n.astype(str).str.startswith("step")].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    ax.fill_between(num.n, num.f_recovery, num.f_collapse, color=C_COL, alpha=0.10, lw=0)
    ax.plot(num.n, num.f_collapse, "o-", color=C_COL, ms=3.5, lw=1.4)
    ax.plot(num.n, num.f_recovery, "o-", color=C_REC, ms=3.5, lw=1.4)
    for yv in (step.f_collapse, step.f_recovery):
        ax.axhline(yv, ls=(0, (4, 2)), lw=1.0, color=META)
        ax.text(340, yv, " step\n limit", color=META, fontsize=7, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels([2, 4, 8, 16, 32, 64, 128])
    ax.set_xlim(1.7, 330)
    ax.set_ylim(0, 1.3)
    ax.text(120, 1.03, "collapse", color=C_COL, fontsize=8, ha="right", va="top")
    ax.text(120, 0.145, "recovery", color=C_REC, fontsize=8, ha="right", va="bottom")
    ax.text(13, 0.47, "both states stable", fontsize=8, color=C_COL, ha="center")
    ax.text(1.85, 0.02, "$n$ = 1: no switch at any $f$", fontsize=7, color=META)
    ax.set_xlabel("Hill exponent of neighbour influence, $n$")
    ax.set_ylabel("niche drive, $f$")
    ax.set_title("Cooperativity widens the bistable window")
    panel_letter(ax, "a")

    ax = axes[1]
    ax.plot(num.n, num.pct_transitioned_at_collapse, "o-", color=C_COL, ms=3.5, lw=1.4)
    ax.axhline(step.pct_transitioned_at_collapse, ls=(0, (4, 2)), lw=1.0, color=META)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels([2, 4, 8, 16, 32, 64, 128])
    ax.set_xlim(1.7, 330)
    ax.set_ylim(0, 57)
    ax.text(340, step.pct_transitioned_at_collapse, " 50%\n step\n limit",
            color=META, fontsize=7, va="center")
    ax.annotate("4.7% at $n$ = 2", xy=(2.15, 4.4), xytext=(9, 4.0), fontsize=8,
                color=C_COL, va="center",
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C_COL))
    ax.set_xlabel("Hill exponent of neighbour influence, $n$")
    ax.set_ylabel("epithelium transitioned\nat collapse (%)")
    ax.set_title("Shallow influence gives less warning")
    panel_letter(ax, "b")

    fig.tight_layout()
    fig.savefig(OUT / "fig2_cooperativity.png")
    plt.close(fig)


# ------------------------------------------------------------------- figure 3
def figure3():
    """Tissue-level threshold, irreversibility, separatrix and size scaling.

    Methods
    -------
    1. Ten-node Boolean convergence network on periodic contact graphs of 900
       cells, relaxed to a fixed point by per-cell random-asynchronous update.
    2. Coupling enters Vmem and GJIC only, as (1 - c) * rule + c * (neighbour
       mean), thresholded at 0.5.
    3. a: well-mixed 20% aberrant seed; aberrant fraction after relaxation
       against coupling, five contact graphs, mean of 40 replicates.
    4. b: niche drive stepped up from an all-differentiated tissue and down
       from an all-aberrant one, state carried between steps.
    5. c: replicates taken over against initial aberrant fraction, five
       coupling strengths, 8 replicates each.
    6. d: thresholds re-measured on graphs of 900 to 14,400 cells.
    """
    cu = pd.read_csv(RESULTS / "results_aim2_curves.csv")
    tb = pd.read_csv(RESULTS / "results_two_branches.csv")
    sx = pd.read_csv(RESULTS / "results_separatrix.csv")
    fs = pd.read_csv(RESULTS / "results_fss.csv")
    sf = pd.read_csv(RESULTS / "results_survival_fss.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    ax = axes[0, 0]
    for g, (lab, col) in GEO.items():
        d = cu[cu.geometry == g].sort_values("c")
        ax.plot(d.c, d.csc, lw=1.5, color=col, label=lab)
    ax.axvline(0.5, ls=(0, (4, 2)), lw=1.0, color=META)
    ax.text(0.515, 0.222, "$c$* = 0.50", fontsize=7, color=META, va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.235)
    ax.set_xlabel("junctional coupling, $c$")
    ax.set_ylabel("aberrant fraction")
    ax.set_title("One threshold across five geometries")
    ax.legend(loc="lower left", fontsize=7, handlelength=1.4, borderpad=0.2,
              labelspacing=0.25)
    panel_letter(ax, "a")

    ax = axes[0, 1]
    for c_, alpha in ((0.0, 0.45), (0.6, 1.0)):
        p = tb[tb.c == c_].groupby(["branch", "sigma"]).csc.mean().unstack("branch")
        ax.plot(p.index, p["from DIFF (up)"], color=C_UP, lw=1.6, alpha=alpha)
        ax.plot(p.index, p["from CSC (down)"], color=C_DOWN, lw=1.6, alpha=alpha)
    p = tb[tb.c == 0.6].groupby(["branch", "sigma"]).csc.mean().unstack("branch")
    ax.fill_between(p.index, p["from DIFF (up)"], p["from CSC (down)"],
                    color=META, alpha=0.10, lw=0)
    ax.text(0.70, 0.40, "outcome set by history,\nnot by the niche",
            fontsize=8, color=META, ha="center")
    ax.text(0.97, 1.03, "from aberrant (down)", fontsize=8, color=C_DOWN, ha="right")
    ax.text(0.97, 0.07, "from differentiated (up), $c$ = 0.6", fontsize=8,
            color=C_UP, ha="right")
    ax.text(0.26, 0.37, "$c$ = 0", fontsize=7.5, color=C_UP)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.04, 1.12)
    ax.set_xlabel("niche drive, $\\sigma$")
    ax.set_ylabel("aberrant fraction")
    ax.set_title("Collapse does not reverse when the niche does")
    panel_letter(ax, "b")

    ax = axes[1, 0]
    cs = sorted(sx.c.unique())
    cols = plt.cm.viridis(np.linspace(0.08, 0.86, len(cs)))
    for c_, col in zip(cs, cols):
        d = sx[sx.c == c_].sort_values("p0")
        ax.plot(d.p0, d.p_takeover, lw=1.5, color=col, label=f"$c$ = {c_:g}")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("initial aberrant fraction, $p_0$")
    ax.set_ylabel("replicates taken over")
    ax.set_title("Stronger coupling demands a larger seed")
    ax.legend(loc="center left", bbox_to_anchor=(0.26, 0.52), fontsize=7,
              handlelength=1.4, borderpad=0.2, labelspacing=0.25)
    panel_letter(ax, "c")

    ax = axes[1, 1]
    for g in ("tri6", "moore8"):
        col = GEO[g][1]
        d = sf[sf.geometry == g].sort_values("N")
        ax.plot(d.N, d.p_surv50, "o-", ms=4, lw=1.5, color=col)
        d = fs[fs.geometry == g].dropna(subset=["N"]).sort_values("N")
        ax.plot(d.N, d.pc, "o--", ms=4, mfc="white", lw=1.2, color=col)
    ax.set_xscale("log")
    ax.set_xticks([900, 2500, 6400, 14400])
    ax.set_xticklabels(["900", "2.5k", "6.4k", "14k"])
    ax.set_xlim(700, 20000)
    ax.set_ylim(0.30, 0.53)
    ax.text(780, 0.515, "site percolation (open, dashed): drifts", fontsize=7.5, color=META)
    ax.text(780, 0.313, "survival threshold (filled, solid): flat", fontsize=7.5, color=META)
    ax.text(15500, 0.470, "triangular", fontsize=7, color=GEO["tri6"][1], ha="right")
    ax.text(15500, 0.372, "square", fontsize=7, color=GEO["moore8"][1], ha="right")
    ax.set_xlabel("cells in the tissue, $N$")
    ax.set_ylabel("threshold seed fraction")
    ax.set_title("A separatrix, not a critical point")
    panel_letter(ax, "d")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_tissue.png")
    plt.close(fig)


# ------------------------------------------------------------------- figure 4
SIDE = 30.0


def _focus(A, pos, ctr, m, kref=8.0):
    """The m cells nearest `ctr` on the torus, relaxed at full coupling."""
    t = cg.Tissue(A, c=1.0, pos=pos, norm="degree", k_ref=kref)
    t.seed_compact(m, centre=ctr, side=SIDE)
    idx = np.nonzero(t.csc_field())[0]
    t.run(np.random.default_rng(13))
    return idx, t.csc_field()


def figure4():
    """Retention of a compact focus against its size.

    Methods
    -------
    1. A compact focus of m aberrant cells placed in an otherwise
       differentiated tissue of 900 cells and relaxed at full coupling, c = 1.0.
    2. The focus is the m cells nearest a centre, measured on the torus; ties at
       the cut distance broken by cell index.
    3. a: four contact graphs, six replicate tissues each; line is the replicate
       mean, band the full replicate range.
    4. b, c: single foci of 12 and 16 cells on the same square lattice, centred
       away from the periodic boundary.
    5. Fill marks cells aberrant after relaxation; outline marks cells seeded
       aberrant at the start.
    """
    new = pd.read_csv(RESULTS / "results_aim3_escape.csv")
    new = new[new.norm == "degree"]
    g4 = {
        "moore8": GEO["moore8"], "tri6": GEO["tri6"],
        "delaunay_0.0": ("Delaunay, $\\eta$ = 0", "#C05621"),
        "delaunay_0.8": ("Delaunay, $\\eta$ = 0.8", "#E8A87C"),
    }
    A, pos = cg.torus_moore8(30)
    ctr = np.array([15.0, 15.0])
    f12 = _focus(A, pos, ctr, 12)
    f16 = _focus(A, pos, ctr, 16)

    fig = plt.figure(figsize=(7.2, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1], wspace=0.30,
                          left=0.085, right=0.995, bottom=0.26, top=0.86)

    ax = fig.add_subplot(gs[0, 0])
    for g, (lab, col) in g4.items():
        s = new[new.geometry == g].groupby("m").retained_frac
        ax.fill_between(s.mean().index, s.min(), s.max(), color=col, alpha=0.15, lw=0)
        ax.plot(s.mean().index, s.mean(), "o-", ms=3.2, lw=1.4, color=col, label=lab)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 9, 16, 36, 100, 196])
    ax.set_xticklabels([1, 2, 4, 9, 16, 36, 100, 196])
    ax.set_xlim(0.85, 260)
    ax.set_ylim(-0.05, 1.10)
    ax.set_xlabel("cells in the focus, $m$")
    ax.set_ylabel("focus retained")
    ax.set_title("Escape begins at a size set by geometry")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.3, borderpad=0.2,
              labelspacing=0.25)
    panel_letter(ax, "a", dx=-0.10)

    for k, (f, ttl) in enumerate([(f12, "12 cells: cleared"),
                                  (f16, "16 cells: 12 survive")]):
        ax = fig.add_subplot(gs[0, k + 1])
        idx, final = f
        seeded = set(idx.tolist())
        half = 5.5
        sel = np.where((np.abs(pos[:, 0] - ctr[0]) <= half)
                       & (np.abs(pos[:, 1] - ctr[1]) <= half))[0]
        for i in sel:
            x, y = pos[i]
            ax.add_patch(Rectangle(
                (x - .46, y - .46), .92, .92,
                facecolor=C_AB if final[i] else C_DIFF,
                edgecolor="#1A365D" if i in seeded else "none",
                lw=1.1 if i in seeded else 0))
        ax.set_xlim(ctr[0] - half - .6, ctr[0] + half + .6)
        ax.set_ylim(ctr[1] - half - .6, ctr[1] + half + .6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(ttl, pad=8)
        panel_letter(ax, "bc"[k], dx=-0.16, dy=1.02)

    fig.text(0.70, 0.055,
             "outline: cells seeded aberrant        fill: aberrant after relaxation",
             fontsize=7, color=META, ha="center")
    fig.savefig(OUT / "fig4_escape.png")
    plt.close(fig)


if __name__ == "__main__":
    figure2()
    figure3()
    figure4()
    print("wrote fig2_cooperativity.png, fig3_tissue.png, fig4_escape.png to", OUT)
