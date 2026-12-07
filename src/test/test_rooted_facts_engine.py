"""Unit tests for the shared representation-agnostic rooted-facts engine."""

from __future__ import annotations

import numpy as np
import pytest

from treetracer.rf._rooted_facts_engine import (
    _SplitHashTable,
    _lookup_tree_right_children,
)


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
