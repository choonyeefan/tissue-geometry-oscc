"""
parity_gate.py - Aim 1 gate for the graph route.

The published lattice results are reproduced not by re-deriving them but by
showing that `contact_graph.Tissue` on a periodic Moore-8 torus graph is the
SAME OPERATOR as `gjic_lattice.Lattice`. Three tests, in increasing strength:

  A  cell-autonomous parity   - at c = 0, target fields agree elementwise
  B  coupled-operator parity  - at every c tested, on random tissue states,
                                all ten target fields agree elementwise.
                                RNG-free and therefore decisive: identical
                                targets from identical states means the same
                                dynamical system, so any later difference can
                                only come from the geometry.
  C  outcome parity           - relaxed end states agree on the published
                                compact-block and well-mixed cases.
"""
import numpy as np
import gjic_lattice as gl
import contact_graph as cg

L = 30


def _lat_from_flat(S_flat, L):
    return S_flat.reshape(L, L, cg.NN).copy()


def test_A_autonomous(n_states=200, seed=11):
    rng = np.random.default_rng(seed)
    A, pos = cg.torus_moore8(L)
    bad = 0
    for (st, ar, fa) in gl.cm.SCENARIOS.values():
        lat = gl.Lattice(L=L, c=0.0, stiff=st, are=ar, fat1=fa)
        tis = cg.Tissue(A, c=0.0, stiff=st, are=ar, fat1=fa, pos=pos)
        for _ in range(n_states // len(gl.cm.SCENARIOS)):
            S = rng.integers(0, 2, (L * L, cg.NN)).astype(np.int8)
            tis.S = S.copy(); lat.S = _lat_from_flat(S, L)
            bad += int((tis.targets() != lat.targets(rng).reshape(L * L, cg.NN)).sum())
    return bad


def test_B_coupled(cs=(0.1, 0.25, 0.475, 0.5, 0.525, 0.6, 0.8, 1.0),
                   n_states=42, seed=12):
    rng = np.random.default_rng(seed)
    A, pos = cg.torus_moore8(L)
    rows = []
    for c in cs:
        bad = 0
        for (st, ar, fa) in gl.cm.SCENARIOS.values():
            lat = gl.Lattice(L=L, c=c, stiff=st, are=ar, fat1=fa)
            tis = cg.Tissue(A, c=c, stiff=st, are=ar, fat1=fa, pos=pos)
            for _ in range(max(1, n_states // len(gl.cm.SCENARIOS))):
                S = rng.integers(0, 2, (L * L, cg.NN)).astype(np.int8)
                tis.S = S.copy(); lat.S = _lat_from_flat(S, L)
                bad += int((tis.targets() != lat.targets(rng).reshape(L * L, cg.NN)).sum())
        rows.append((c, bad))
    return rows


def _block_indices(side, L):
    o = (L - side) // 2
    ii, jj = np.meshgrid(np.arange(o, o + side), np.arange(o, o + side), indexing="ij")
    return (ii * L + jj).ravel()


def test_C_outcomes(seed=0):
    A, pos = cg.torus_moore8(L)
    out = []
    for side in (1, 2, 3, 4, 12):
        rng = np.random.default_rng(seed)
        lat = gl.Lattice(L=L, c=1.0).seed_block(side, rng); lat.run(rng)
        rng = np.random.default_rng(seed)
        tis = cg.Tissue(A, c=1.0, pos=pos).seed_indices(_block_indices(side, L)); tis.run(rng)
        out.append(("block%d" % side, side * side,
                    int(lat.csc_field().sum()), int(tis.csc_field().sum())))
    for c in (0.0, 0.475, 0.55, 0.6, 0.8, 1.0):
        rng = np.random.default_rng(seed)
        lat = gl.Lattice(L=L, c=c).seed_mixture(0.20, rng); lat.run(rng)
        mask = np.random.default_rng(seed).random((L, L)) < 0.20
        rng = np.random.default_rng(seed)
        tis = cg.Tissue(A, c=c, pos=pos).seed_indices(np.nonzero(mask.ravel())[0])
        tis.run(rng)
        out.append(("mix0.20 c=%.3f" % c, L * L,
                    int(lat.csc_field().sum()), int(tis.csc_field().sum())))
    return out


if __name__ == "__main__":
    print("A  autonomous-parity mismatched target entries:", test_A_autonomous())
    print("B  coupled-operator parity")
    for c, bad in test_B_coupled():
        print("     c=%-6.3f mismatched target entries: %d" % (c, bad))
    print("C  outcome parity   (case, cells, lattice CSC, graph CSC)")
    for row in test_C_outcomes():
        flag = "ok" if row[2] == row[3] else "DIFFER"
        print("     %-18s n=%-4d lattice=%-4d graph=%-4d  %s" % (*row, flag))
