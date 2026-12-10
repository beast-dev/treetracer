"""Parity and persistence tests for sparse-only RF snapshots."""

from __future__ import annotations

import numpy as np
import pytest

from treetracer.rf import (
    rf_distance_with_rooted_facts_from_newick_iter,
    rf_distance_with_sparse_snapshots_from_newick_iter,
    rf_distance_with_snapshots_from_newick_iter,
)
from treetracer.rf.sparse_snapshots import (
    count_sparse_columns,
    dense_clade_bits_from_sparse,
    dense_presence_from_sparse,
    sparse_clade_tip_indices,
    sparse_snapshot_from_npz,
    sparse_snapshot_from_rooted_facts,
    sparse_snapshot_npz_payload,
)
from treetracer.rf._worker import compute_rf
from treetracer.rf.rooted_facts import rooted_facts_npz_payload


TREES = (
    "((A:1,B:1):1,(C:1,D:1):1);",
    "((A:1,C:1):1,(B:1,D:1):1);",
    "((A:1,D:1):1,(B:1,C:1):1);",
)
NAMES = tuple(f"tree-{index}" for index in range(len(TREES)))


@pytest.mark.parametrize("rooted", [False, True])
def test_sparse_wrapper_reconstructs_established_dense_snapshot(rooted):
    dense = rf_distance_with_snapshots_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
        rooted=rooted,
    )
    sparse_names, sparse_rf, sparse = (
        rf_distance_with_sparse_snapshots_from_newick_iter(
            list(NAMES),
            iter(TREES),
            [{}],
            [0] * len(TREES),
            rooted=rooted,
        )
    )

    dense_names, dense_rf, presence, leaves, n_clades, clade_bits = dense
    assert sparse_names == dense_names
    np.testing.assert_array_equal(sparse_rf, dense_rf)
    assert sparse.tree_names == NAMES
    assert sparse.leaf_names == tuple(leaves)
    assert sparse.n_clades == n_clades
    assert sparse.rooted is rooted
    np.testing.assert_array_equal(
        dense_presence_from_sparse(sparse),
        presence,
    )
    np.testing.assert_array_equal(
        dense_clade_bits_from_sparse(sparse),
        clade_bits,
    )
    np.testing.assert_array_equal(
        count_sparse_columns(sparse, [0, 2]),
        presence[[0, 2]].sum(axis=0),
    )
    assert sparse_clade_tip_indices(sparse) == [
        tuple(np.flatnonzero(row)) for row in clade_bits
    ]


def test_sparse_snapshot_npz_round_trip(tmp_path):
    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
        rooted=False,
    )
    path = tmp_path / "sparse_snapshot.npz"
    np.savez(path, **sparse_snapshot_npz_payload(sparse))

    with np.load(path, allow_pickle=False) as persisted:
        loaded = sparse_snapshot_from_npz(persisted)

    assert loaded.tree_names == sparse.tree_names
    assert loaded.leaf_names == sparse.leaf_names
    assert loaded.n_clades == sparse.n_clades
    assert loaded.rooted is False
    np.testing.assert_array_equal(loaded.packed_clades, sparse.packed_clades)
    np.testing.assert_array_equal(loaded.row_offsets, sparse.row_offsets)
    np.testing.assert_array_equal(
        loaded.column_indices,
        sparse.column_indices,
    )


def test_rooted_facts_are_a_sparse_presence_snapshot():
    _, _, rooted_facts = rf_distance_with_rooted_facts_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
    )
    sparse = sparse_snapshot_from_rooted_facts(rooted_facts)

    assert sparse.rooted is True
    assert sparse.n_entries == rooted_facts.clade_columns.size
    np.testing.assert_array_equal(
        sparse.column_indices,
        rooted_facts.clade_columns.reshape(-1),
    )
    assert all(
        len(sparse.row_columns(row)) == rooted_facts.nodes_per_tree
        for row in range(sparse.n_trees)
    )


def test_rooted_facts_sparse_loader_skips_heights_and_splits():
    _, _, rooted_facts = rf_distance_with_rooted_facts_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
    )
    payload = rooted_facts_npz_payload(rooted_facts)
    forbidden = {
        "rooted_facts_node_heights",
        "rooted_facts_root_heights",
        "rooted_facts_split_ids",
        "rooted_facts_split_table",
    }

    class TrackingSnapshot:
        files = list(payload)

        def __init__(self):
            self.accessed = set()

        def __getitem__(self, key):
            self.accessed.add(key)
            if key in forbidden:
                raise AssertionError(f"unexpected heavy facts load: {key}")
            return payload[key]

    persisted = TrackingSnapshot()
    sparse = sparse_snapshot_from_npz(persisted)

    assert sparse.tree_names == rooted_facts.tree_names
    assert sparse.n_entries == rooted_facts.clade_columns.size
    assert persisted.accessed.isdisjoint(forbidden)


def test_count_sparse_columns_can_limit_work_to_requested_columns():
    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
        rooted=True,
    )
    presence = dense_presence_from_sparse(sparse)
    requested = [1, sparse.n_clades - 1]

    counts = count_sparse_columns(
        sparse,
        [0, 1],
        columns=requested,
    )

    np.testing.assert_array_equal(
        counts,
        presence[[0, 1]][:, requested].sum(axis=0),
    )


def test_count_sparse_columns_preserves_order_handles_edge_cases_and_uint16():
    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
        rooted=True,
    )
    presence = dense_presence_from_sparse(sparse)

    # Unsorted requested columns + duplicate rows match dense sum in caller order.
    unsorted = [sparse.n_clades - 1, 0, 2, 1]
    dup_rows = [2, 0, 2, 1]
    got = count_sparse_columns(sparse, dup_rows, columns=unsorted)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(
        got,
        presence[dup_rows][:, unsorted].sum(axis=0),
    )

    # Empty rows and empty requested columns.
    np.testing.assert_array_equal(
        count_sparse_columns(sparse, [], columns=unsorted),
        np.zeros(len(unsorted), dtype=np.int64),
    )
    np.testing.assert_array_equal(
        count_sparse_columns(sparse, [0, 1], columns=[]),
        np.zeros(0, dtype=np.int64),
    )

    # >255 rows exercises the uint16 accumulator path without overflowing uint8.
    many_rows = [0] * 300
    got_many = count_sparse_columns(sparse, many_rows, columns=unsorted)
    np.testing.assert_array_equal(got_many, presence[0, unsorted].astype(np.int64) * 300)

    # Invalid requested columns raise IndexError.
    for bad in ([-1], [sparse.n_clades], [1, 1]):
        with pytest.raises(IndexError):
            count_sparse_columns(sparse, [0], columns=bad)


def test_sparse_clade_sizes_matches_decoded_tip_indices_and_validates_columns():
    from treetracer.rf.sparse_snapshots import (
        sparse_clade_sizes,
        sparse_clade_tip_indices,
    )

    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(NAMES),
        iter(TREES),
        [{}],
        [0] * len(TREES),
        rooted=True,
    )
    expected = np.array(
        [len(tips) for tips in sparse_clade_tip_indices(sparse)],
        dtype=np.int64,
    )
    all_sizes = sparse_clade_sizes(sparse)
    assert all_sizes.dtype == np.int64
    np.testing.assert_array_equal(all_sizes, expected)

    subset = [sparse.n_clades - 1, 0, 2]
    np.testing.assert_array_equal(sparse_clade_sizes(sparse, subset), expected[subset])
    np.testing.assert_array_equal(sparse_clade_sizes(sparse, []), np.zeros(0, dtype=np.int64))
    assert sparse_clade_tip_indices(sparse, []) == []
    for bad in ([-1], [sparse.n_clades]):
        with pytest.raises(IndexError):
            sparse_clade_sizes(sparse, bad)


def test_rf_worker_writes_only_sparse_unrooted_snapshot(tmp_path):
    matrix_path = tmp_path / "RF_SPARSE.npy"

    result_names, _, details = compute_rf(
        list(NAMES),
        list(TREES),
        [{}],
        [0] * len(TREES),
        str(matrix_path),
        is_rooted=False,
    )

    assert result_names == list(NAMES)
    assert details["sparse_snapshot_used"] is True
    assert details["sparse_snapshot_source"] == "sparse_endpoint"
    snapshot_path = tmp_path / "RF_SPARSE_snapshots.npz"
    with np.load(snapshot_path, allow_pickle=False) as persisted:
        sparse = sparse_snapshot_from_npz(persisted)
        assert sparse.tree_names == NAMES
        assert sparse.rooted is False
        assert "presence" not in persisted.files
        assert "bipartition_bits" not in persisted.files
        assert "leaf_names" not in persisted.files


def test_rf_worker_retains_uint32_when_distances_exceed_uint16(tmp_path, monkeypatch):
    """RF distances > 65,535 (>32k taxa) must be saved as uint32 without wrapping."""
    import treetracer.rf.rf as rf_mod

    _, _, sample_sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        list(NAMES), iter(TREES), [{}], [0] * len(TREES), rooted=False,
    )
    large_rf = np.array(
        [[0, 182778, 70000], [182778, 0, 150000], [70000, 150000, 0]],
        dtype=np.uint32,
    )
    monkeypatch.setattr(
        rf_mod,
        "rf_distance_with_sparse_snapshots_from_newick_iter",
        lambda *a, **kw: (list(NAMES), large_rf, sample_sparse),
    )

    matrix_path = tmp_path / "RF_LARGE.npy"
    compute_rf(list(NAMES), list(TREES), [{}], [0] * len(TREES), str(matrix_path), is_rooted=False)

    saved = np.load(matrix_path)
    assert saved.dtype == np.uint32
    np.testing.assert_array_equal(saved, large_rf)


def test_decode_buffer_avoids_copy_for_immutable_bytes_but_copies_bytearray():
    from treetracer.rf.sparse_snapshots import _decode_buffer

    raw_bytes = bytes([1, 2, 3, 4])
    view = _decode_buffer(raw_bytes, key="k", dtype=np.dtype(np.uint8), shape=(2, 2))
    assert view.flags.writeable is False
    assert np.shares_memory(view, np.frombuffer(raw_bytes, dtype=np.uint8))

    raw_mut = bytearray([1, 2, 3, 4])
    copied = _decode_buffer(raw_mut, key="k", dtype=np.dtype(np.uint8), shape=(2, 2))
    raw_mut[0] = 99
    assert int(copied[0, 0]) == 1


def test_compute_rf_worker_entry_streams_newicks_and_closes_on_error(
    tmp_path, monkeypatch
):
    import types
    import treetracer.rf._worker as rf_worker
    from treetracer.db.process_trees import process_nexus_trees_streaming
    from treetracer.db.tree_manager import TreeManagerPandas
    from treetracer.rf._subprocess_worker import compute_rf_worker_entry

    trees_path = tmp_path / "stream.trees"
    trees_path.write_text(
        "".join(f"{t}\n" for t in TREES),
        encoding="utf-8",
    )
    dm = TreeManagerPandas()
    process_nexus_trees_streaming(str(trees_path), dm, file_source="stream.trees")
    dm.flush()
    descs = [
        {
            "name": r.name,
            "newick_offset": int(r.newick_offset),
            "newick_length": int(r.newick_length),
            "file_source": r.file_source,
            "group_name": r.group_name,
        }
        for r in dm._trees.itertuples(index=False)
    ]
    tmap = dm.get_translate_map("stream.trees")
    save_path = tmp_path / "RF_STREAM.npy"

    # 1. Real end-to-end run via streaming generator
    res = compute_rf_worker_entry(
        tree_descriptors=descs,
        source_file_paths={"stream.trees": str(trees_path)},
        translate_maps={"stream.trees": tmap},
        save_path=str(save_path),
        rf_name="RF_STREAM",
        is_rooted=True,
    )
    assert len(res["result_names"]) == len(TREES)
    assert save_path.exists()

    # 2. Verify lazy generator + deterministic handle close on mid-stream error
    opened_handles = []
    real_open = open

    def tracking_open(file, mode="r", *args, **kwargs):
        fh = real_open(file, mode, *args, **kwargs)
        if str(file) == str(trees_path) and "b" in mode:
            opened_handles.append(fh)
        return fh

    def failing_compute_rf(names, newicks, *args, **kwargs):
        assert isinstance(newicks, types.GeneratorType)
        first = next(newicks)
        assert first == TREES[0]
        assert opened_handles and not opened_handles[-1].closed
        raise RuntimeError("boom mid-stream")

    monkeypatch.setattr("builtins.open", tracking_open)
    monkeypatch.setattr(rf_worker, "compute_rf", failing_compute_rf)
    with pytest.raises(RuntimeError, match="boom mid-stream"):
        compute_rf_worker_entry(
            tree_descriptors=descs,
            source_file_paths={"stream.trees": str(trees_path)},
            translate_maps={"stream.trees": tmap},
            save_path=str(save_path),
            rf_name="RF_STREAM",
            is_rooted=True,
        )
    assert opened_handles and all(fh.closed for fh in opened_handles)
