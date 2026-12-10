"""Unit tests for the pure-NumPy Sister-Clade Jaccard Instability engine."""

from __future__ import annotations

import numpy as np
import pytest

from treetracer.clade_freq.sister_instability import (
    CladeBackend,
    _format_pct,
    _format_top_sisters,
    _packed_intersections,
    _pairwise_jaccard,
    compute_sister_instability,
    compute_sister_instability_from_arrays,
    compute_sister_instability_from_npz,
    format_tip_instability_tsv,
    packed_clades_backend,
)
from treetracer.rf import rf_distance_with_rooted_facts_from_newick_iter
from treetracer.rf.rooted_facts import rooted_facts_npz_payload


_TOY_NEWICKS = (
    "((((A:1,B:1):1,R:1):1,C:1):1,(D:1,E:1):1);",
    "((((A:1,B:1):1,R:1):1,C:1):1,(D:1,E:1):1);",
    "(((A:1,B:1):1,C:1):1,((D:1,E:1):1,R:1):1);",
    "(((A:1,B:1):1,C:1):1,(D:1,(E:1,R:1):1):1);",
)


def _rooted_facts_from_newicks(newicks, *, translate_maps=None):
    names = [f"tree-{i}" for i in range(len(newicks))]
    _, _, facts = rf_distance_with_rooted_facts_from_newick_iter(
        names, iter(newicks), translate_maps or [{}], [0] * len(newicks),
    )
    return facts


def _clade_col_by_taxa(facts):
    """Map frozenset of quote-stripped taxon names -> clade column index."""
    leaves = [str(name).strip("'\"") for name in facts.leaf_names]
    bits = np.unpackbits(facts.packed_clades, axis=1, bitorder="little")[:, : facts.n_taxa]
    return {
        frozenset(leaves[idx] for idx in np.flatnonzero(bits[col])): col
        for col in range(facts.n_clades)
    }


def _pack_clades(bit_rows):
    return np.packbits(np.asarray(bit_rows, dtype=np.uint8), axis=1, bitorder="little")


def _assert_opt_approx(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected, abs=1e-12)


def test_6taxon_toy_exact(tmp_path):
    """Matches every tip and clade value in Table 1 of the implementation guide."""
    facts = _rooted_facts_from_newicks(_TOY_NEWICKS)

    path = tmp_path / "toy6.npz"
    np.savez(path, **rooted_facts_npz_payload(facts))
    col_by_taxa = _clade_col_by_taxa(facts)
    expected_clades = {
        frozenset({"A", "B"}): (0.0, 0.0, 0.5, 1.0),
        frozenset({"D", "E"}): (0.0, 0.0, 1.0 / 3.0, 0.75),
        frozenset({"E", "R"}): (None, 0.0, 0.0, None),
        frozenset({"A", "B", "C"}): (None, 0.0, 0.0, None),
        frozenset({"A", "B", "R"}): (0.0, None, 0.0, None),
        frozenset({"D", "E", "R"}): (None, 0.0, 0.0, None),
        frozenset({"A", "B", "C", "R"}): (0.0, None, 0.0, None),
    }

    with np.load(path, allow_pickle=False) as snap:
        clade_metrics, tip_rows = compute_sister_instability_from_npz(
            snap,
            row_indices_1=[0, 1],
            row_indices_2=[2, 3],
            clade_columns=[col_by_taxa[c] for c in expected_clades],
        )

    assert len(tip_rows) == 6
    assert tip_rows[0]["taxon"] == "R"

    by_tip = {row["taxon"]: row for row in tip_rows}
    expected_tips = {
        "A": (0.0, 0.0, 0.0, 0.0),
        "B": (0.0, 0.0, 0.0, 0.0),
        "C": (0.0, 0.0, 1.0 / 6.0, 1.0 / 3.0),
        "D": (0.0, 0.25, 3.0 / 16.0, 0.125),
        "E": (0.0, 0.5, 0.375, 0.25),
        "R": (0.0, 0.25, 0.5625, 0.875),
    }
    for taxon, (e_i1, e_i2, e_icomb, e_d) in expected_tips.items():
        row = by_tip[taxon]
        assert row["instab_1"] == pytest.approx(e_i1, abs=1e-12)
        assert row["instab_2"] == pytest.approx(e_i2, abs=1e-12)
        assert row["combined_instability"] == pytest.approx(e_icomb, abs=1e-12)
        assert row["d_sis"] == pytest.approx(e_d, abs=1e-12)
        assert row["r2_sis"] == pytest.approx((0.5 * e_d / e_icomb) if e_icomb > 0 else 0.0, abs=1e-12)
        assert row["n_eff_1"] == pytest.approx(1.0 / (1.0 - e_i1), abs=1e-12)
        assert row["n_eff_2"] == pytest.approx(1.0 / (1.0 - e_i2), abs=1e-12)
        assert row["n_eff_comb"] == pytest.approx(1.0 / (1.0 - e_icomb), abs=1e-12)
        # Exact variance-like decomposition for equal disjoint groups (w1=w2=0.5).
        assert row["combined_instability"] == pytest.approx(
            0.5 * row["instab_1"] + 0.5 * row["instab_2"] + 0.5 * row["d_sis"], abs=1e-12,
        )

    assert (by_tip["R"]["n_sisters_1"], by_tip["R"]["n_sisters_2"], by_tip["R"]["n_sisters_comb"]) == (1, 2, 3)
    assert by_tip["R"]["p_cherry_1"] == pytest.approx(0.0, abs=1e-12)
    assert by_tip["R"]["p_cherry_2"] == pytest.approx(0.5, abs=1e-12)
    assert by_tip["R"]["top_sister_1"] == "2-tip sister (100%)"
    assert "1-tip cherry (50%)" in by_tip["R"]["top_sister_2"]
    assert "2-tip sister (50%)" in by_tip["R"]["top_sister_2"]

    for clade, (e_i1, e_i2, e_icomb, e_d) in expected_clades.items():
        m = clade_metrics[col_by_taxa[clade]]
        assert m.clade_instability == pytest.approx(e_icomb, abs=1e-12)
        assert m.n_eff_comb == pytest.approx(1.0 / (1.0 - e_icomb), abs=1e-12)
        _assert_opt_approx(m.instab_1, e_i1)
        _assert_opt_approx(m.n_eff_1, None if e_i1 is None else 1.0 / (1.0 - e_i1))
        _assert_opt_approx(m.instab_2, e_i2)
        _assert_opt_approx(m.n_eff_2, None if e_i2 is None else 1.0 / (1.0 - e_i2))
        _assert_opt_approx(m.d_sis, e_d)
        _assert_opt_approx(m.r2_sis, None if e_d is None else 1.0)


def test_7taxon_jumping_cherry():
    """Tips R1/R2 score 0.0 while their cherry {R1, R2} scores I_comb=0.5625, D_sis=0.875."""
    t1 = "((((A:1,B:1):1,(R1:1,R2:1):1):1,C:1):1,(D:1,E:1):1);"
    t2 = "((((A:1,B:1):1,(R1:1,R2:1):1):1,C:1):1,(D:1,E:1):1);"
    t3 = "(((A:1,B:1):1,C:1):1,((D:1,E:1):1,(R1:1,R2:1):1):1);"
    t4 = "(((A:1,B:1):1,C:1):1,(D:1,(E:1,(R1:1,R2:1):1):1):1);"
    facts = _rooted_facts_from_newicks([t1, t2, t3, t4])
    col_by_taxa = _clade_col_by_taxa(facts)

    targets = [
        frozenset({"R1", "R2"}),
        frozenset({"A", "B"}),
        frozenset({"D", "E"}),
    ]
    clade_metrics, tip_rows = compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=[0, 1],
        row_indices_2=[2, 3],
        clade_columns=[col_by_taxa[t] for t in targets],
    )

    by_tip = {row["taxon"]: row for row in tip_rows}
    for tip in ("R1", "R2"):
        assert by_tip[tip]["instab_1"] == 0.0
        assert by_tip[tip]["instab_2"] == 0.0
        assert by_tip[tip]["combined_instability"] == 0.0
        assert by_tip[tip]["d_sis"] == 0.0
        assert by_tip[tip]["p_cherry_1"] == pytest.approx(1.0, abs=1e-12)
        assert by_tip[tip]["p_cherry_2"] == pytest.approx(1.0, abs=1e-12)

    cherry = clade_metrics[col_by_taxa[frozenset({"R1", "R2"})]]
    assert cherry.instab_1 == pytest.approx(0.0, abs=1e-12)
    assert cherry.instab_2 == pytest.approx(0.25, abs=1e-12)
    assert cherry.clade_instability == pytest.approx(0.5625, abs=1e-12)
    assert cherry.d_sis == pytest.approx(0.875, abs=1e-12)

    ab = clade_metrics[col_by_taxa[frozenset({"A", "B"})]]
    assert ab.clade_instability == pytest.approx(0.5, abs=1e-12)
    assert ab.d_sis == pytest.approx(1.0, abs=1e-12)

    de = clade_metrics[col_by_taxa[frozenset({"D", "E"})]]
    assert de.clade_instability == pytest.approx(4.0 / 15.0, abs=1e-12)
    assert de.d_sis == pytest.approx(0.6, abs=1e-12)


def test_polytomy_vs_switcher_ranking():
    """Shared 4-way uncertainty scores Comb.=0.75, D_sis=0.0; clean switcher ranks #1 by D_sis=1.0."""
    # Polytomy subtrees where X pairs uniformly with P1, P2, P3, P4 (4 disjoint singletons).
    poly = [
        "(((X:1,P1:1):1,P2:1):1,(P3:1,P4:1):1)",
        "(((X:1,P2:1):1,P3:1):1,(P4:1,P1:1):1)",
        "(((X:1,P3:1):1,P4:1):1,(P1:1,P2:1):1)",
        "(((X:1,P4:1):1,P1:1):1,(P2:1,P3:1):1)",
    ]
    # Group 1: R stably sister to {A,B}; Group 2: R stably sister to {C,D}.
    g1 = [f"((((A:1,B:1):1,R:1):1,(C:1,D:1):1):1,{p}:1);" for p in poly]
    g2 = [f"(((A:1,B:1):1,((C:1,D:1):1,R:1):1):1,{p}:1);" for p in poly]
    facts = _rooted_facts_from_newicks(g1 + g2)

    _, tip_rows = compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=[0, 1, 2, 3],
        row_indices_2=[4, 5, 6, 7],
    )

    by_tip = {row["taxon"]: row for row in tip_rows}
    assert by_tip["X"]["instab_1"] == pytest.approx(0.75, abs=1e-12)
    assert by_tip["X"]["instab_2"] == pytest.approx(0.75, abs=1e-12)
    assert by_tip["X"]["combined_instability"] == pytest.approx(0.75, abs=1e-12)
    assert by_tip["X"]["n_eff_1"] == pytest.approx(4.0, abs=1e-12)
    assert by_tip["X"]["n_eff_2"] == pytest.approx(4.0, abs=1e-12)
    assert by_tip["X"]["n_eff_comb"] == pytest.approx(4.0, abs=1e-12)
    assert by_tip["X"]["d_sis"] == pytest.approx(0.0, abs=1e-12)

    assert by_tip["R"]["instab_1"] == pytest.approx(0.0, abs=1e-12)
    assert by_tip["R"]["instab_2"] == pytest.approx(0.0, abs=1e-12)
    assert by_tip["R"]["combined_instability"] == pytest.approx(0.5, abs=1e-12)
    assert by_tip["R"]["n_eff_1"] == pytest.approx(1.0, abs=1e-12)
    assert by_tip["R"]["n_eff_2"] == pytest.approx(1.0, abs=1e-12)
    assert by_tip["R"]["n_eff_comb"] == pytest.approx(2.0, abs=1e-12)
    assert by_tip["R"]["d_sis"] == pytest.approx(1.0, abs=1e-12)
    assert tip_rows[0]["taxon"] == "R"


def test_rare_clade_no_stray_spike():
    """Clade at (0.99, 0.001) gets I_comb ~= 0.002 under tree-weighted union pooling."""
    # C = {T0, T1} paired with A = {T2, T3} in tree 0, B = {T4, T5} in tree 1, absent in tree 2.
    facts = _rooted_facts_from_newicks([
        "(((T0:1,T1:1):1,(T2:1,T3:1):1):1,(T4:1,T5:1):1);",
        "(((T0:1,T1:1):1,(T4:1,T5:1):1):1,(T2:1,T3:1):1);",
        "((T0:1,(T1:1,T2:1):1):1,(T3:1,(T4:1,T5:1):1):1);",
    ])
    c_col = _clade_col_by_taxa(facts)[frozenset({"T0", "T1"})]
    # G1: 990 trees (C, A) + 10 without C; G2: 1 stray tree (C, B) + 999 without C.
    split_ids = np.vstack([
        np.repeat(facts.split_ids[0:1], 990, axis=0),
        np.repeat(facts.split_ids[2:3], 10, axis=0),
        facts.split_ids[1:2],
        np.repeat(facts.split_ids[2:3], 999, axis=0),
    ])
    clade_metrics, _ = compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades,
        split_table=facts.split_table,
        split_ids=split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=range(0, 1000),
        row_indices_2=range(1000, 2000),
        clade_columns=[c_col],
    )
    m = clade_metrics[c_col]
    assert m.instab_1 == pytest.approx(0.0, abs=1e-12)
    assert m.instab_2 == pytest.approx(0.0, abs=1e-12)
    assert m.d_sis == pytest.approx(1.0, abs=1e-12)
    assert m.clade_instability == pytest.approx(2.0 * (990.0 / 991.0) * (1.0 / 991.0), abs=1e-12)
    assert m.clade_instability < 0.003


def test_overlapping_rows_deduplicated():
    """Subset R2 <= R1 gives I_comb == I_1 with zero double-counting; R1 == R2 gives D_sis == 0."""
    facts = _rooted_facts_from_newicks([_TOY_NEWICKS[0], _TOY_NEWICKS[2], _TOY_NEWICKS[3]])
    ab_col = _clade_col_by_taxa(facts)[frozenset({"A", "B"})]
    common = dict(
        packed_clades=facts.packed_clades, split_table=facts.split_table,
        split_ids=facts.split_ids, leaf_names=facts.leaf_names, clade_columns=[ab_col],
    )
    # R2 = {1, 2} is a strict subset of R1 = {0, 1, 2}, plus duplicate index inside R1.
    clade_metrics, tip_rows = compute_sister_instability_from_arrays(
        **common, row_indices_1=[0, 1, 2, 2], row_indices_2=[1, 2],
    )
    for row in tip_rows:
        assert row["combined_instability"] == pytest.approx(row["instab_1"], abs=1e-12)
        assert 0.0 <= row["r2_sis"] <= 1.0
    assert clade_metrics[ab_col].clade_instability == pytest.approx(clade_metrics[ab_col].instab_1, abs=1e-12)

    # Identical selections R1 == R2 -> D_sis == 0 everywhere, I_1 == I_2 == I_comb.
    clade_same, tips_same = compute_sister_instability_from_arrays(
        **common, row_indices_1=[0, 1, 2], row_indices_2=[0, 1, 2],
    )
    for row in tips_same:
        assert row["d_sis"] == pytest.approx(0.0, abs=1e-12)
        assert row["r2_sis"] == pytest.approx(0.0, abs=1e-12)
        assert row["instab_1"] == pytest.approx(row["combined_instability"], abs=1e-12)
        assert row["instab_2"] == pytest.approx(row["combined_instability"], abs=1e-12)
    assert clade_same[ab_col].d_sis == pytest.approx(0.0, abs=1e-12)


def test_packed_vs_matmul_parity():
    """k_c = 300 sister sets match between bitwise AND+popcount and FP32 U @ U.T."""
    rng = np.random.default_rng(20261123)
    n_taxa, k_sisters = 64, 300

    seen, sister_bits = set(), []
    while len(sister_bits) < k_sisters:
        row = np.zeros(n_taxa, dtype=np.uint8)
        row[rng.choice(np.arange(1, n_taxa), size=int(rng.integers(1, 20)), replace=False)] = 1
        if (key := row.tobytes()) not in seen:
            seen.add(key)
            sister_bits.append(row)

    sister_arr = np.vstack(sister_bits)
    parent_arr = sister_arr.copy()
    parent_arr[:, 0] = 1
    packed_clades = _pack_clades(np.vstack([np.eye(n_taxa, dtype=np.uint8), sister_arr, parent_arr]))
    sizes = np.bitwise_count(packed_clades).sum(axis=1, dtype=np.int32)
    sisters = np.arange(n_taxa, n_taxa + k_sisters, dtype=np.intp)

    np.testing.assert_allclose(
        _pairwise_jaccard(packed_clades, sizes, sisters, n_taxa, packed_threshold=1000),
        _pairwise_jaccard(packed_clades, sizes, sisters, n_taxa, packed_threshold=0),
        atol=1e-12, rtol=0.0,
    )

    split_table = np.column_stack([
        np.arange(n_taxa + k_sisters, n_taxa + 2 * k_sisters, dtype=np.uint32),
        np.zeros(k_sisters, dtype=np.uint32),
        sisters.astype(np.uint32),
    ])
    common = dict(
        packed_clades=packed_clades, split_table=split_table,
        split_ids=np.arange(k_sisters, dtype=np.uint32)[:, None],
        leaf_names=[f"T{i}" for i in range(n_taxa)],
        row_indices_1=range(0, 150), row_indices_2=range(150, 300),
    )
    _, tips_packed = compute_sister_instability_from_arrays(**common, packed_threshold=1000)
    _, tips_matmul = compute_sister_instability_from_arrays(**common, packed_threshold=256)

    t0_packed = next(r for r in tips_packed if r["taxon"] == "T0")
    t0_matmul = next(r for r in tips_matmul if r["taxon"] == "T0")
    for field in ("instab_1", "instab_2", "combined_instability", "n_eff_1", "n_eff_2", "n_eff_comb", "d_sis"):
        assert t0_packed[field] == pytest.approx(t0_matmul[field], abs=1e-12)
    assert t0_matmul["n_sisters_comb"] == k_sisters
    assert t0_matmul["top_sister_1"].endswith("(1%)")


def test_root_stem_and_quoted_names():
    """Root-stem splits (parent == root_column) and quoted NEXUS taxon names score cleanly."""
    facts = _rooted_facts_from_newicks([
        "('T_root':1,(\"T_a\":1,(B:1,C:1):1):1);",
        "((\"T_a\":1,'T_root':1):1,(B:1,C:1):1);",
    ])
    assert np.any(facts.split_table[:, 0] == facts.root_column)

    _, tip_rows = compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades, split_table=facts.split_table,
        split_ids=facts.split_ids, leaf_names=facts.leaf_names,
        row_indices_1=[0], row_indices_2=[1],
    )
    by_tip = {row["taxon"]: row for row in tip_rows}
    assert set(by_tip.keys()) == {"T_root", "T_a", "B", "C"}
    # T_root switches from {T_a, B, C} (size 3) to {T_a} (size 1): J=1/3 -> D_sis=2/3, I_comb=1/3.
    assert by_tip["T_root"]["d_sis"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert by_tip["T_root"]["combined_instability"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert (by_tip["T_root"]["p_cherry_1"], by_tip["T_root"]["p_cherry_2"]) == (pytest.approx(0.0, abs=1e-12), pytest.approx(1.0, abs=1e-12))
    assert by_tip["T_root"]["top_sister_1"] == "3-tip sister (100%)"
    assert by_tip["T_root"]["top_sister_2"] == "1-tip cherry (100%)"

    from treetracer.clade_freq.sister_instability import _format_pct

    assert (_format_pct(1.0), _format_pct(0.999), _format_pct(0.002)) == ("100%", ">99%", "<1%")


def test_npz_selective_reads_preloaded_reuse_and_tsv():
    """Loader skips heavy arrays, supports preloaded packed_clades/leaf_names, and formats TSV."""
    facts = _rooted_facts_from_newicks([_TOY_NEWICKS[0], _TOY_NEWICKS[2]])
    payload = rooted_facts_npz_payload(facts)

    class _SpySnapshot(dict):
        def __init__(self, data):
            super().__init__(data)
            self.accessed = set()
        @property
        def files(self):
            return list(self.keys())
        def __getitem__(self, key):
            self.accessed.add(key)
            return super().__getitem__(key)

    spy_default = _SpySnapshot(payload)
    _, tip_rows_default = compute_sister_instability_from_npz(spy_default, row_indices_1=[0], row_indices_2=[1])
    assert spy_default.accessed.isdisjoint({"rooted_facts_clade_columns", "rooted_facts_node_heights", "rooted_facts_root_heights"})

    spy_reused = _SpySnapshot(payload)
    _, tip_rows_reused = compute_sister_instability_from_npz(
        spy_reused, row_indices_1=[0], row_indices_2=[1],
        packed_clades=facts.packed_clades, leaf_names=facts.leaf_names,
    )
    assert "rooted_facts_packed_clades" not in spy_reused.accessed
    assert "rooted_facts_leaf_names" not in spy_reused.accessed
    assert tip_rows_reused == tip_rows_default

    with pytest.raises(ValueError, match="rooted facts"):
        compute_sister_instability_from_npz(
            {"sparse_snapshot_format_version": np.asarray(1, dtype=np.uint8)},
            row_indices_1=[0], row_indices_2=[1],
        )

    lines = format_tip_instability_tsv(tip_rows_default).strip().splitlines()
    assert len(lines) == 1 + len(tip_rows_default)
    assert lines[0].startswith("taxon\td_sis\tr2_sis\tn_eff_1\tn_eff_2\tn_eff_comb\tinstab_1\tinstab_2\tcombined_instability\t")
    assert lines[1].startswith("R\t1.000000\t1.000000\t1.000000\t1.000000\t2.000000\t")


def test_custom_backend_swap_parity():
    """Swapping a non-bitpacked CladeBackend into the shared engine matches packed parity."""
    facts = _rooted_facts_from_newicks(_TOY_NEWICKS)
    bits = np.unpackbits(facts.packed_clades, axis=1, bitorder="little")[:, : facts.n_taxa]
    leaf_sets = [frozenset(np.flatnonzero(bits[c]).tolist()) for c in range(facts.n_clades)]

    def _tip_map(_split_table):
        out = np.full(facts.n_clades, -1, dtype=np.int32)
        for col, s in enumerate(leaf_sets):
            if len(s) == 1:
                out[col] = next(iter(s))
        return out

    def _sizes(cols):
        return np.array([len(leaf_sets[int(c)]) for c in cols], dtype=np.int32)

    def _quads(sisters, _sizes_arr, _col_to_taxon, query_cols):
        k = len(sisters)
        sets = [leaf_sets[int(c)] for c in sisters]
        j = np.eye(k, dtype=np.float64)
        for a in range(k):
            for b in range(a + 1, k):
                inter = len(sets[a] & sets[b])
                union = len(sets[a] | sets[b])
                j[a, b] = j[b, a] = float(inter) / float(union) if union else 0.0
        return np.einsum("ij,ij->j", query_cols, j @ query_cols)

    backend = CladeBackend(
        n_clades=facts.n_clades,
        n_taxa=facts.n_taxa,
        tip_taxon_map=_tip_map,
        clade_sizes=_sizes,
        jaccard_quadratic_forms=_quads,
    )
    all_cols = list(range(facts.n_clades))
    cm_custom, tips_custom = compute_sister_instability(
        backend=backend,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=[0, 1],
        row_indices_2=[2, 3],
        clade_columns=all_cols,
    )
    cm_packed, tips_packed = compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=[0, 1],
        row_indices_2=[2, 3],
        clade_columns=all_cols,
    )

    assert set(cm_custom) == set(cm_packed)
    for col in cm_packed:
        for field in ("clade_instability", "instab_1", "instab_2", "d_sis", "r2_sis", "n_eff_comb", "n_eff_1", "n_eff_2"):
            _assert_opt_approx(getattr(cm_custom[col], field), getattr(cm_packed[col], field))
    assert [r["taxon"] for r in tips_custom] == [r["taxon"] for r in tips_packed]
    for r_c, r_p in zip(tips_custom, tips_packed):
        for field in ("d_sis", "r2_sis", "instab_1", "instab_2", "combined_instability", "n_eff_1", "n_eff_2", "n_eff_comb", "p_cherry_1", "p_cherry_2"):
            assert r_c[field] == pytest.approx(r_p[field], abs=1e-12)
        assert (r_c["top_sister_1"], r_c["top_sister_2"]) == (r_p["top_sister_1"], r_p["top_sister_2"])


def test_packed_intersections_odd_widths_and_sparsity():
    """Packed intersections match exact dense dot product across odd widths and sparsity regimes."""
    rng = np.random.default_rng(20261207)
    for n_taxa in (5, 8, 56, 57, 64, 65, 73, 128, 130):
        for sparsity in (0.05, 0.5, 1.0):
            k = 24
            bits = np.zeros((k, n_taxa), dtype=np.uint8)
            if sparsity == 0.05:
                for r in range(k):
                    bits[r, rng.choice(n_taxa, size=max(2, n_taxa // 16), replace=False)] = 1
            elif sparsity == 0.5:
                half_t = max(2, n_taxa // 2)
                bits[:, :half_t] = rng.integers(0, 2, size=(k, half_t), dtype=np.uint8)
                bits[:, 0] = 1
            else:
                bits = rng.integers(0, 2, size=(k, n_taxa), dtype=np.uint8)
                bits[:, 0] = 1
            packed = np.packbits(bits, axis=1, bitorder="little")
            expected = bits.astype(np.float64) @ bits.astype(np.float64).T
            np.testing.assert_allclose(
                _packed_intersections(packed, n_taxa, packed_threshold=100),
                expected, atol=0.0, rtol=0.0,
            )
            np.testing.assert_allclose(
                _packed_intersections(packed, n_taxa, packed_threshold=0),
                expected, atol=0.0, rtol=0.0,
            )


def test_cherry_block_quadratic_forms_and_edge_cases():
    """All cherry-block / k=2 / pure-internal fast paths match exact dense reference."""
    rng = np.random.default_rng(20261207)
    n_taxa = 73
    # 4 cherries (cols 0..3), 20 internal clades (cols 4..23), 1 empty clade (col 24).
    rows = np.zeros((25, n_taxa), dtype=np.uint8)
    for t in range(4):
        rows[t, t] = 1
    for i in range(4, 24):
        rows[i, rng.choice(n_taxa, size=int(rng.integers(2, 18)), replace=False)] = 1
    packed_f = np.asfortranarray(np.packbits(rows, axis=1, bitorder="little"))
    sizes = rows.sum(axis=1, dtype=np.int32)
    col_to_taxon = np.full(25, -1, dtype=np.int32)
    col_to_taxon[:4] = np.arange(4, dtype=np.int32)
    backend = packed_clades_backend(packed_f, n_taxa, packed_threshold=8)

    cases = [
        np.array([0, 1, 2], dtype=np.intp),                    # all cherries
        np.array([0, 4], dtype=np.intp),                       # k=2 cherry + internal
        np.array([4, 5], dtype=np.intp),                       # k=2 internal + internal
        np.array([0, 1, 4], dtype=np.intp),                    # mixed, k_int == 1
        np.array([0, 2, 4, 5, 6, 7], dtype=np.intp),           # mixed, k_int <= threshold
        np.concatenate([np.array([0, 1]), np.arange(4, 24)]),  # mixed, k_int > threshold
        np.arange(4, 24, dtype=np.intp),                       # pure internal > threshold
        np.array([0, 24], dtype=np.intp),                      # k=2 with degenerate size-0 row
        np.array([0, 1, 24], dtype=np.intp),                   # mixed k_int==1 with size-0 row
        np.array([0, 1, 24, 4], dtype=np.intp),                # mixed k_int>=2 with size-0 row
    ]
    for sisters in cases:
        k = len(sisters)
        P = rng.random((k, 3))
        P /= P.sum(axis=0, keepdims=True)
        got = backend.jaccard_quadratic_forms(sisters, sizes[sisters], col_to_taxon, P)
        sub = rows[sisters].astype(np.float64)
        inter = sub @ sub.T
        s = sizes[sisters].astype(np.float64)
        union = s[:, None] + s[None, :] - inter
        j_ref = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
        expected = np.einsum("ij,ij->j", P, j_ref @ P)
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0.0)


def test_format_top_sisters_tie_break_parity():
    """Fast _format_top_sisters matches full-sort tie breaking across >=5%, <5%, and empty cases."""
    def _ref_format(sisters, probs, sizes):
        if probs is None or not len(observed := np.flatnonzero(probs > 0.0)):
            return "—"
        ordered = sorted(
            observed.tolist(),
            key=lambda i: (-float(probs[i]), int(sizes[sisters[i]]), int(sisters[i])),
        )
        kept = [i for i in ordered if float(probs[i]) >= 0.05][:2] or ordered[:1]
        return ", ".join(
            f"{m}-tip {'cherry' if m == 1 else 'sister'} ({_format_pct(float(probs[i]))})"
            for i in kept
            for m in (int(sizes[int(sisters[i])]),)
        )

    sizes = np.array([1, 2, 1, 2, 3, 5, 1, 4], dtype=np.int32)
    sisters = np.array([5, 3, 1, 2, 0, 4, 6, 7], dtype=np.intp)
    cases = [
        None,
        np.zeros(len(sisters), dtype=np.float64),
        # All < 0.05 with exact probability tie broken by size then column ID.
        np.array([0.04, 0.04, 0.04, 0.04, 0.02, 0.0, 0.04, 0.01]),
        # Multiple >= 0.05 with exact probability & size ties.
        np.array([0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0]),
        # Single >= 0.05 among many tiny probs.
        np.array([0.01, 0.02, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01]),
        # Exactly two >= 0.05 with exact probability tie broken by size then column ID.
        np.array([0.40, 0.40, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]),
        # Three >= 0.05 where 3rd beats 1st (exercises linear top-2 scan).
        np.array([0.10, 0.20, 0.30, 0.01, 0.01, 0.01, 0.01, 0.01]),
        # Empty arrays.
        np.empty(0, dtype=np.float64),
    ]
    for probs in cases:
        s = sisters[: len(probs)] if probs is not None else sisters
        expected = _ref_format(s, probs, sizes)
        assert _format_top_sisters(s, probs, sizes=sizes) == expected
        assert _format_top_sisters(s, probs, sizes=sizes, sister_sizes=sizes[s]) == expected


def test_real_trees_end_to_end_uncompressed_parity(parsed_full):
    """Full optimized pipeline matches an uncompressed dense reference on 100 real BEAST trees."""
    tmap, names, newicks = parsed_full
    _, _, facts = rf_distance_with_rooted_facts_from_newick_iter(
        names, iter(newicks), [tmap], [0] * len(names),
    )
    half = facts.n_trees // 2
    r1 = list(range(0, half))
    r2 = list(range(half, facts.n_trees))
    counts = np.bincount(facts.clade_columns.ravel(), minlength=facts.n_clades)
    cons_cols = np.argsort(-counts)[: min(2 * facts.n_taxa, facts.n_clades)].tolist()

    # Independent uncompressed dense reference backend (no bit-packing or cherry-block shortcuts).
    bits = np.unpackbits(facts.packed_clades, axis=1, bitorder="little")[:, : facts.n_taxa]
    dense_sizes = bits.sum(axis=1, dtype=np.int32)

    def _dense_tip_map(_split_table):
        out = np.full(facts.n_clades, -1, dtype=np.int32)
        tips = np.flatnonzero(dense_sizes == 1)
        out[tips] = np.argmax(bits[tips], axis=1).astype(np.int32)
        return out

    def _dense_quads(sisters, _s_arr, _col_to_taxon, query_cols):
        sub = bits[sisters].astype(np.float64)
        inter = sub @ sub.T
        s = dense_sizes[sisters].astype(np.float64)
        union = s[:, None] + s[None, :] - inter
        j = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
        return np.einsum("ij,ij->j", query_cols, j @ query_cols)

    ref_backend = CladeBackend(
        n_clades=facts.n_clades,
        n_taxa=facts.n_taxa,
        tip_taxon_map=_dense_tip_map,
        clade_sizes=lambda cols: dense_sizes[cols],
        jaccard_quadratic_forms=_dense_quads,
    )

    cm_opt, tips_opt = compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=r1,
        row_indices_2=r2,
        clade_columns=cons_cols,
    )
    cm_ref, tips_ref = compute_sister_instability(
        backend=ref_backend,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=r1,
        row_indices_2=r2,
        clade_columns=cons_cols,
    )

    assert len(tips_opt) == facts.n_taxa
    assert set(cm_opt) == set(cm_ref)
    for col in cm_ref:
        for field in ("clade_instability", "instab_1", "instab_2", "d_sis", "r2_sis", "n_eff_comb", "n_eff_1", "n_eff_2"):
            _assert_opt_approx(getattr(cm_opt[col], field), getattr(cm_ref[col], field))

    by_opt = {r["taxon"]: r for r in tips_opt}
    by_ref = {r["taxon"]: r for r in tips_ref}
    assert set(by_opt) == set(by_ref)
    for taxon, r_r in by_ref.items():
        r_o = by_opt[taxon]
        for field in ("d_sis", "r2_sis", "instab_1", "instab_2", "combined_instability", "n_eff_1", "n_eff_2", "n_eff_comb", "p_cherry_1", "p_cherry_2"):
            assert r_o[field] == pytest.approx(r_r[field], abs=1e-12)
        assert (r_o["top_sister_1"], r_o["top_sister_2"]) == (r_r["top_sister_1"], r_r["top_sister_2"])
    # Verify output list ordering matches its documented sort key.
    assert tips_opt == sorted(
        tips_opt, key=lambda r: (-r["d_sis"], -r["combined_instability"], r["taxon"])
    )


def test_sister_instability_reports_monotonic_progress_across_k1_and_kge2():
    """Progress callback receives monotonic fractions in [0, 1) across both loops."""
    facts = _rooted_facts_from_newicks(_TOY_NEWICKS)
    seen: list[float] = []
    compute_sister_instability_from_arrays(
        packed_clades=facts.packed_clades,
        split_table=facts.split_table,
        split_ids=facts.split_ids,
        leaf_names=facts.leaf_names,
        row_indices_1=[0, 1],
        row_indices_2=[2, 3],
        clade_columns=list(range(facts.n_clades)),
        progress=seen.append,
    )
    assert seen
    assert seen[0] == 0.0
    assert all(0.0 <= f < 1.0 for f in seen)
    assert seen == sorted(seen)
