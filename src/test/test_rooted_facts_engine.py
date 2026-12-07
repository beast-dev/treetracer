"""Unit tests for the shared representation-agnostic rooted-facts engine."""

from __future__ import annotations

import numpy as np
import pytest

from treetracer.rf import rf_distance_with_sparse_snapshots_from_newick_iter
import treetracer.rf._rooted_facts_engine as eng
from treetracer.rf._rooted_facts_engine import (
    CladeCatalog,
    _SplitHashTable,
    _check_split_arrays_invariants,
    _default_worker_count,
    _derive_block_arrays,
    _lookup_tree_right_children,
    derive_rooted_facts,
)
from treetracer.rf.rooted_facts import rooted_facts_from_sparse
from treetracer.rf.sparse_snapshots import SparseSnapshot


BINARY_TREES = (
    "((A:1.25,B:2.5):3.0,(C:1.5,(D:0.5,E:2.0):1.0):2.5);",
    "(((A:0.75,C:1.25):2.0,B:3.0):1.5,(D:1.0,E:1.5):2.0);",
    "((A:1.25,B:2.5):3.0,(C:1.5,(D:0.5,E:2.0):1.0):2.5);",
    "(A:4.0,(B:3.0,(C:2.0,(D:1.0,E:0.5):0.5):1.0):1.0);",
    "((D:0.8,E:1.2):2.2,((A:1.1,B:0.9):1.4,C:2.3):0.7);",
)
BINARY_NAMES = tuple(f"t{i}" for i in range(len(BINARY_TREES)))


def test_lookup_tree_right_children_resolves_64bit_h_lo_collision():
    cand_cols = np.array([[10, 11, 12, 13]], dtype=np.uint32)
    cand_pos = np.array([[0, 1, 2, 3]], dtype=np.intp)
    cand_h_lo = np.array([[10, 42, 42, 99]], dtype=np.uint64)
    cand_h_hi = np.array([[1, 100, 200, 3]], dtype=np.uint64)
    right_cols, right_pos = _lookup_tree_right_children(
        cand_cols,
        cand_pos,
        cand_h_lo,
        cand_h_hi,
        np.array([[42, 42, 10, 99]], dtype=np.uint64),
        np.array([[200, 100, 1, 3]], dtype=np.uint64),
    )
    np.testing.assert_array_equal(
        right_cols, np.array([[12, 11, 10, 13]], dtype=np.uint32)
    )
    np.testing.assert_array_equal(
        right_pos, np.array([[2, 1, 0, 3]], dtype=np.intp)
    )

    with pytest.raises(ValueError, match="binary trees"):
        _lookup_tree_right_children(
            cand_cols,
            cand_pos,
            cand_h_lo,
            cand_h_hi,
            np.array([[42, 42, 10, 999]], dtype=np.uint64),
            np.array([[200, 100, 1, 3]], dtype=np.uint64),
        )


def test_split_hash_table_deduplicates_rehashes_and_rejects_conflicts():
    rng = np.random.default_rng(7)
    n_uniq = 1_500
    parents = np.arange(10, 10 + n_uniq, dtype=np.uint64)
    lo = rng.integers(0, 500, size=n_uniq, dtype=np.uint64)
    hi = (lo + 1000).astype(np.uint32)
    pool_keys = (parents << np.uint64(32)) | lo

    idx = rng.integers(0, n_uniq, size=6_000)
    idx = np.concatenate([np.arange(n_uniq), idx, np.arange(50), np.arange(50)])
    keys = pool_keys[idx]
    his = hi[idx]

    ht = _SplitHashTable(expected_splits=16)
    ids1 = ht.insert_block(keys[:3_000], his[:3_000])
    ids2 = ht.insert_block(keys[3_000:], his[3_000:])
    all_ids = np.concatenate([ids1, ids2])
    table = ht.to_split_table()

    assert len(table) == n_uniq
    recon_keys = (table[all_ids, 0].astype(np.uint64) << np.uint64(32)) | table[
        all_ids, 1
    ].astype(np.uint64)
    np.testing.assert_array_equal(recon_keys, keys)
    np.testing.assert_array_equal(table[all_ids, 2], his)

    with pytest.raises(ValueError, match="binary trees"):
        ht.insert_block(pool_keys[:1], np.array([hi[0] + 1], dtype=np.uint32))


def test_check_split_arrays_invariants_validates_size_xor_min_leaf_and_order():
    # Clades: 0={0}, 1={1}, 2={2}, 3={0,1}, 4=root={0,1,2}.
    cat = CladeCatalog(
        sizes=np.array([1, 1, 1, 2, 3], dtype=np.uint32),
        first=np.array([0, 1, 2, 0, 0], dtype=np.uint32),
        h_lo=np.array([11, 22, 44, 11 ^ 22, 11 ^ 22 ^ 44], dtype=np.uint64),
        h_hi=np.array([101, 202, 404, 101 ^ 202, 101 ^ 202 ^ 404], dtype=np.uint64),
    )
    p = np.array([3, 4], dtype=np.uint32)
    l = np.array([0, 2], dtype=np.uint32)
    r = np.array([1, 3], dtype=np.uint32)
    _check_split_arrays_invariants(cat, p, l, r)

    # Violating lo < hi, size sum, h_hi XOR, or min_leaf must each raise.
    with pytest.raises(ValueError, match="binary trees"):
        _check_split_arrays_invariants(cat, p, r, l)
    with pytest.raises(ValueError, match="binary trees"):
        _check_split_arrays_invariants(
            cat, np.array([4], dtype=np.uint32), np.array([0], dtype=np.uint32), np.array([1], dtype=np.uint32)
        )
    bad_hi = CladeCatalog(cat.sizes, cat.first, cat.h_lo, cat.h_hi.copy())
    bad_hi.h_hi[3] ^= np.uint64(1)
    with pytest.raises(ValueError, match="binary trees"):
        _check_split_arrays_invariants(bad_hi, p, l, r)
    bad_first = CladeCatalog(cat.sizes, cat.first.copy(), cat.h_lo, cat.h_hi)
    bad_first.first[3] = 1
    with pytest.raises(ValueError, match="binary trees"):
        _check_split_arrays_invariants(bad_first, p, l, r)


def test_derive_block_arrays_reconstructs_splits_and_heights():
    # Tree: ((0:1.0, 1:2.0):3.0, 2:4.0); clades 0..2 are tips, 3={0,1}, 4=root.
    # Root distances: {0,1}=3, tip0=4, tip1=5, tip2=4 -> root_height=5.
    cat = CladeCatalog(
        sizes=np.array([1, 1, 1, 2, 3], dtype=np.uint32),
        first=np.array([0, 1, 2, 0, 0], dtype=np.uint32),
        h_lo=np.array([11, 22, 44, 11 ^ 22, 11 ^ 22 ^ 44], dtype=np.uint64),
        h_hi=np.array([101, 202, 404, 101 ^ 202, 101 ^ 202 ^ 404], dtype=np.uint64),
    )
    cols = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    lens = np.array([[1.0, 2.0, 4.0, 3.0]], dtype=np.float32)
    node_h = np.empty((1, 4), dtype=np.float32)
    root_h = np.empty(1, dtype=np.float32)

    pair_keys, hi = _derive_block_arrays(cols, lens, cat, 4, node_h, root_h)

    np.testing.assert_allclose(root_h, np.array([5.0], dtype=np.float32))
    np.testing.assert_allclose(node_h, np.array([[1.0, 0.0, 1.0, 2.0]], dtype=np.float32))
    splits = {
        (int(k >> np.uint64(32)), int(k & np.uint64(0xFFFF_FFFF)), int(h))
        for k, h in zip(pair_keys, hi)
    }
    assert splits == {(3, 0, 1), (4, 2, 3)}


def test_derive_rooted_facts_deduplicates_splits_and_returns_readonly_arrays():
    cat = CladeCatalog(
        sizes=np.array([1, 1, 1, 2, 3], dtype=np.uint32),
        first=np.array([0, 1, 2, 0, 0], dtype=np.uint32),
        h_lo=np.array([11, 22, 44, 11 ^ 22, 11 ^ 22 ^ 44], dtype=np.uint64),
        h_hi=np.array([101, 202, 404, 101 ^ 202, 101 ^ 202 ^ 404], dtype=np.uint64),
    )
    cols = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.uint32)
    lens = np.array([[1.0, 2.0, 4.0, 3.0], [2.0, 1.0, 3.0, 2.0]], dtype=np.float32)

    derived = derive_rooted_facts(cols, lens, 4, lambda _ex, _w: cat)

    assert len(derived.split_table) == 2
    assert np.all(derived.split_ids[:, 1:] > derived.split_ids[:, :-1])
    np.testing.assert_allclose(derived.root_heights, np.array([5.0, 4.0], dtype=np.float32))
    for arr in (derived.node_heights, derived.root_heights, derived.split_ids, derived.split_table):
        assert arr.flags.writeable is False


def test_v3_rooted_facts_two_taxa_and_multiblock_parity(monkeypatch):
    _, _, snap2 = rf_distance_with_sparse_snapshots_from_newick_iter(
        ["t0", "t1"],
        iter(["(A:1.5,B:2.5);", "(A:3.0,B:1.0);"]),
        [{}],
        [0, 0],
        rooted=True,
        lengths=True,
    )
    f2 = rooted_facts_from_sparse(snap2)
    assert f2.n_observed_splits == 1
    np.testing.assert_allclose(f2.root_heights, np.array([2.5, 3.0], dtype=np.float32))

    _, _, snap = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(BINARY_NAMES),
        iter(BINARY_TREES),
        [{}],
        [0] * len(BINARY_TREES),
        rooted=True,
        lengths=True,
    )
    ref = rooted_facts_from_sparse(snap)

    monkeypatch.setattr(eng, "_BLOCK_ENTRIES", 1)
    multi = rooted_facts_from_sparse(snap)
    np.testing.assert_array_equal(multi.node_heights, ref.node_heights)
    np.testing.assert_array_equal(multi.root_heights, ref.root_heights)
    assert multi.n_observed_splits == ref.n_observed_splits
    for row in range(snap.n_trees):
        got_set = {tuple(x) for x in multi.split_table[multi.split_ids[row]].tolist()}
        ref_set = {tuple(x) for x in ref.split_table[ref.split_ids[row]].tolist()}
        assert got_set == ref_set


def test_singletons_prefix_fast_path_matches_general_fallback():
    # Ordered singleton-prefix synthetic block: compare fast path vs general path.
    cat = CladeCatalog(
        sizes=np.array([1, 1, 1, 2, 3], dtype=np.uint32),
        first=np.array([0, 1, 2, 0, 0], dtype=np.uint32),
        h_lo=np.array([11, 22, 44, 11 ^ 22, 11 ^ 22 ^ 44], dtype=np.uint64),
        h_hi=np.array([101, 202, 404, 101 ^ 202, 101 ^ 202 ^ 404], dtype=np.uint64),
    )
    cols = np.array([[0, 1, 2, 3]], dtype=np.uint32)
    lens = np.array([[1.0, 2.0, 4.0, 3.0]], dtype=np.float32)
    nh_fast, rh_fast = np.empty((1, 4), dtype=np.float32), np.empty(1, dtype=np.float32)
    nh_gen, rh_gen = np.empty((1, 4), dtype=np.float32), np.empty(1, dtype=np.float32)
    pk_fast, hi_fast = _derive_block_arrays(cols, lens, cat, 4, nh_fast, rh_fast, singletons_prefix=True)
    pk_gen, hi_gen = _derive_block_arrays(cols, lens, cat, 4, nh_gen, rh_gen, singletons_prefix=False)
    np.testing.assert_array_equal(nh_fast, nh_gen)
    np.testing.assert_array_equal(rh_fast, rh_gen)
    np.testing.assert_array_equal(pk_fast, pk_gen)
    np.testing.assert_array_equal(hi_fast, hi_gen)

    # Permute column order within each row of a real v3 snapshot to exercise fallback.
    _, _, snap = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(BINARY_NAMES),
        iter(BINARY_TREES),
        [{}],
        [0] * len(BINARY_TREES),
        rooted=True,
        lengths=True,
    )
    ref = rooted_facts_from_sparse(snap)
    w = 2 * snap.n_taxa - 2
    rev_cols = snap.column_indices.reshape(snap.n_trees, w)[:, ::-1].reshape(-1).copy()
    rev_lens = snap.lengths.reshape(snap.n_trees, w)[:, ::-1].reshape(-1).copy()
    perm_snap = SparseSnapshot(
        tree_names=snap.tree_names,
        leaf_names=snap.leaf_names,
        n_clades=snap.n_clades,
        packed_clades=snap.packed_clades,
        row_offsets=snap.row_offsets,
        column_indices=rev_cols,
        rooted=True,
        lengths=rev_lens,
    )
    perm = rooted_facts_from_sparse(perm_snap)
    np.testing.assert_array_equal(perm.root_heights, ref.root_heights)
    np.testing.assert_array_equal(perm.node_heights[:, ::-1], ref.node_heights)
    np.testing.assert_array_equal(perm.split_ids, ref.split_ids)
    np.testing.assert_array_equal(perm.split_table, ref.split_table)


def test_default_worker_count_policy():
    assert _default_worker_count(100, 100, cpu_count=16) == 1
    assert _default_worker_count(500_000, 100_000, cpu_count=2) == 1
    assert _default_worker_count(500_000, 100_000, cpu_count=4) == 2
    assert _default_worker_count(500_000, 100_000, cpu_count=6) == 4
    assert _default_worker_count(500_000, 100_000, cpu_count=16) == 4
    assert _default_worker_count(500_000, 5_000_000, cpu_count=16) == 2


def test_multithreaded_rooted_facts_matches_single_threaded_bit_for_bit(monkeypatch):
    _, _, snap = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(BINARY_NAMES),
        iter(BINARY_TREES),
        [{}],
        [0] * len(BINARY_TREES),
        rooted=True,
        lengths=True,
    )
    monkeypatch.setattr(eng, "_BLOCK_ENTRIES", 1)
    seq = rooted_facts_from_sparse(snap)

    monkeypatch.setattr(eng, "_PARALLEL_MIN_ENTRIES", 1)
    par = rooted_facts_from_sparse(snap)

    np.testing.assert_array_equal(par.node_heights, seq.node_heights)
    np.testing.assert_array_equal(par.root_heights, seq.root_heights)
    np.testing.assert_array_equal(par.split_ids, seq.split_ids)
    np.testing.assert_array_equal(par.split_table, seq.split_table)
