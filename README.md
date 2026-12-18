# Junctional rescue of aberrant cells on measured tissue geometry

Code, contact graphs and result tables for a study of whether gap-junctional correction
of aberrant epithelial cells survives realistic tissue geometry, in the context of oral
submucous fibrosis and its transition to squamous cell carcinoma.

Archived release: [doi:10.17632/s93t7dp4rv.1](https://doi.org/10.17632/s93t7dp4rv.1)
(Mendeley Data, V1). Cite that DOI rather than this repository for a fixed version.

## The model

A published ten-node Boolean network of bioelectric, gap-junctional and Hippo–YAP
convergence in oral keratinocytes (Vmem, GJIC, Src, CaMKII, NF2, MST, LATS, YAP, TEAD,
SOX2) is placed on a contact graph and given a graded junctional term. Each cell's drive
for Vmem and GJIC is

    drive_i = (1 - c) * rule_i + c * (g_i / k_i)

thresholded at 0.5, where `c` is junctional coupling, `g_i` the number of
junction-competent neighbours and `k_i` the cell's degree. Relaxation is per-cell
random-asynchronous to a tissue fixed point.

Four contact geometries: periodic Moore-8 and triangular lattices, and Delaunay
triangulations of Matérn type-II hard-core point processes at three hard-core radii.

`src/osf_model_section7.py` is a separate, one-dimensional model of epithelial
composition whose fold points appear in `results_cooperativity_authors_form.csv`.

## Layout

    src/        all code; run with  PYTHONPATH=. python <script>.py
    results/    every result table, one CSV per experiment
    netlogo/    an independent NetLogo 7.0.4 reimplementation
      JunctionalRescue.nlogox   open in NetLogo 7.0.4 with tissues/ beside it
      NETLOGO_VALIDATION.md     self-check and agreement with the Python results
      tissues/                  Delaunay contact graphs exported from the Python side,
                                so NetLogo runs on exactly the graphs the results used
      behaviorspace/            exported CSVs from the five embedded experiments
    nl/         NetLogo shape definitions, needed by src/make_nlogox.py
    *.png       the figures, built by src/make_figures.py

## Requirements

Python 3.8 or later with numpy, scipy, pandas and matplotlib. NetLogo 7.0.4 for the
model file.

## The gate

    cd src && PYTHONPATH=. python parity_gate.py

Must report 0 mismatched target entries on tests A and B, and identical lattice and
graph columns on test C. Nothing else here is meaningful unless this passes.

## Order the analyses were run

    parity_gate.py          implementation gate
    sweep_aim2.py           coupling sweep, 5 geometries      -> results_aim2_sweep.csv
    analyse_aim2.py         threshold + sharpness summary     -> results_aim2_thresholds.csv
    sharpness.py            c* to 1e-3, logistic widths       -> results_sharpness.csv
    cstar_distribution.py   per-cell c*, both coupling forms  -> results_cstar_percell.csv
    aim3_percolation.py     escape vs surface-to-volume       -> results_aim3_escape.csv
    percolation.py          structural p_c, dynamical p_surv  -> results_percolation.csv
    fss.py                  finite-size calibration of p_c    -> results_fss.csv
    survival_fss.py         p_surv at matched sizes           -> results_survival_fss.csv
    make_figures.py         figures 2 to 4

`src/make_nlogox.py` regenerates `netlogo/JunctionalRescue.nlogox` from source, reading
the shape definitions in `nl/`; it reproduces the committed model file byte for byte.

## Two corrections recorded here

Anyone comparing against an earlier copy of `results_aim3_escape.csv` should know that
the compact-focus selection carried two defects, both fixed, both affecting only the
regular lattices:

1. `seed_compact` applied the periodic minimum image only when a `side` argument was
   passed, and `aim3_percolation.py` passed it for the Delaunay geometries but not for
   the lattices, so lattice foci centred near the edge of the coordinate box were
   clipped by a boundary the graph does not have.
2. The nearest-m cells were selected with an unstable sort, and six to eight cells sit
   at exactly the cut distance for several focus sizes, so the focus depended on the
   numpy build.

The Delaunay columns are unchanged. The largest change is the 16-cell focus on the
square lattice, from 0.500 to 0.625. The NetLogo side carried two independent defects of
its own, documented in `netlogo/NETLOGO_VALIDATION.md`, and its compact-focus seeding has
been replaced by deterministic block seeding.

## Provenance of the borrowed modules

`src/convergence_model.py` and `src/gjic_lattice.py` are verbatim copies of a reference
implementation, included so this repository runs standalone. They are not a fork: if the
originals change, re-copy them and re-run `src/parity_gate.py`. SHA-256 at the time of
copying:

    convergence_model.py  4ab3155f49ca00e3b03f8da7b461d21cbd30468476da923e101d1186a7ec948b
    gjic_lattice.py       b6feeea83ac71f6daa5a8893fdf8770b1121934f283371f6e360cd21b91ada2d

`src/contact_graph.py` deliberately borrows `_autonomous` and `_v` off
`gjic_lattice.Lattice` as unbound methods rather than restating the ten-node rules, so
the published rule set cannot diverge here.

## Licence

Code (`src/`, `netlogo/JunctionalRescue.nlogox`): MIT, see `LICENSE`.

Result tables, contact graphs, BehaviorSpace output and figures: CC BY 4.0, see
`LICENSE-DATA.md`, which also carries the attribution string.

`src/convergence_model.py` and `src/gjic_lattice.py` are the exception: they are verbatim
copies of a reference implementation written for a separate publication, their copyright
rests with its authors, and that publication is the source of record for them.

## Caveats

No parameter here is measured in oral submucous fibrosis. The model carries no time
units, no proliferation, no cell death, no immune compartment and a single tissue layer.
A Boolean fixed point is not a clinical risk. The contact graphs are generated, not
segmented from histology.
