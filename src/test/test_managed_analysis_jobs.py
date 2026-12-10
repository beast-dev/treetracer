"""Managed lifecycle and worker tests for Stage 4 analysis jobs."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from treetracer import state
from treetracer.background_jobs import JobManager, JobState
from treetracer.callbacks import clade_explore, diagnostics, job_reconcile
from treetracer.clade_freq._subprocess_worker import (
    compute_clade_frequencies_worker_entry,
)
from treetracer.ess._rf_trace_worker import compute_rf_trace_worker_entry
from treetracer.rf.sparse_snapshots import (
    SparseSnapshot,
    sparse_snapshot_npz_payload,
)


def _wait_for_terminal(manager, ref, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshot = manager.snapshot(ref)
        if snapshot is not None and snapshot.terminal is not None:
            return snapshot
        time.sleep(0.005)
    pytest.fail("background job did not become terminal")


def _registered_callback(name, register):
    from dash import _callback

    def matches():
        found = []
        for callback_data in _callback.GLOBAL_CALLBACK_MAP.values():
            callback_fn = callback_data.get("callback")
            if callback_fn is None:
                continue
            original = getattr(callback_fn, "__wrapped__", callback_fn)
            if original.__name__ == name:
                found.append(original)
        return found

    found = matches()
    if not found:
        register()
        found = matches()
    assert found
    return found[-1]


def _write_sparse_snapshot(path, presence, bits, leaf_names):
    names = tuple(f"tree-{index}" for index in range(len(presence)))
    column_rows = [np.flatnonzero(row).astype(np.uint32) for row in presence]
    sparse = SparseSnapshot(
        tree_names=names,
        leaf_names=tuple(leaf_names),
        n_clades=bits.shape[0],
        packed_clades=np.packbits(bits, axis=1, bitorder="little"),
        row_offsets=np.asarray(
            [0, *np.cumsum([len(row) for row in column_rows])],
            dtype=np.uint64,
        ),
        column_indices=np.concatenate(column_rows),
        rooted=True,
    )
    np.savez(path, **sparse_snapshot_npz_payload(sparse))
    return sparse


@pytest.fixture(autouse=True)
def _clean_analysis_results():
    state.clear_all_analysis_results()
    yield
    state.clear_all_analysis_results()


def test_rf_trace_worker_memory_maps_and_returns_only_requested_row(tmp_path):
    matrix = np.arange(25, dtype=np.uint16).reshape(5, 5)
    path = tmp_path / "matrix.npy"
    np.save(path, matrix)

    result = compute_rf_trace_worker_entry(
        matrix_path=str(path),
        reference_index=3,
    )

    assert result["matrix_size"] == 5
    assert result["distances"] == matrix[3].tolist()
    assert "matrix" not in result


def test_clade_worker_decodes_only_requested_columns(tmp_path):
    path = tmp_path / "snapshot.npz"
    presence = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
        ],
        dtype=np.uint8,
    )
    bits = np.array(
        [
            [1, 0, 0],
            [0, 1, 1],
            [1, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.uint8,
    )
    _write_sparse_snapshot(path, presence, bits, ("'A'", "B", "C"))

    result = compute_clade_frequencies_worker_entry(
        snapshots_path=str(path),
        columns=[1, 3],
        counts_1=[1, 1],
        counts_2=[2, 1],
        n_trees_1=3,
        n_trees_2=2,
    )

    assert result["leaf_names"] == ["A", "B", "C"]
    assert {row["column_j"] for row in result["rows"]} == {1, 3}
    by_column = {row["column_j"]: row for row in result["rows"]}
    assert by_column[1]["split_key"] == (1, 2)
    assert by_column[1]["freq_1"] == 1 / 3
    assert by_column[1]["freq_1"] != float(np.float32(1 / 3))
    assert by_column[1]["freq_2"] == pytest.approx(1.0)
    assert by_column[3]["split_key"] == (2,)
    assert result["snapshot_input_mode"] == "sparse"


def test_clade_worker_sparse_snapshot_counts_selected_rows(tmp_path):
    presence = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
        ],
        dtype=np.uint8,
    )
    bits = np.array(
        [
            [1, 0, 0],
            [0, 1, 1],
            [1, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.uint8,
    )
    names = tuple(f"tree-{index}" for index in range(len(presence)))
    sparse_path = tmp_path / "sparse_snapshot.npz"
    _write_sparse_snapshot(
        sparse_path,
        presence,
        bits,
        ("'A'", "B", "C"),
    )

    kwargs = {
        "columns": [1, 3],
        "counts_1": None,
        "counts_2": None,
        "n_trees_1": 0,
        "n_trees_2": 0,
        "tree_names_1": list(names[:2]),
        "tree_names_2": list(names[2:]),
        "full_distmat_names": list(names),
    }
    progress_path = tmp_path / "clade_compare.progress"
    sparse_result = compute_clade_frequencies_worker_entry(
        snapshots_path=str(sparse_path),
        progress_path=str(progress_path),
        **kwargs,
    )
    import json

    progress_data = json.loads(progress_path.read_text(encoding="utf-8"))
    assert progress_data["phase"] == "computing"
    assert progress_data["label"] == "Assembling results…"
    assert progress_data["fraction"] == pytest.approx(0.94)

    assert sparse_result["snapshot_input_mode"] == "sparse"
    assert sparse_result["leaf_names"] == ["A", "B", "C"]
    assert sparse_result["n_trees_1"] == 2
    assert sparse_result["n_trees_2"] == 2
    by_column = {
        row["column_j"]: row for row in sparse_result["rows"]
    }
    assert by_column[1]["freq_1"] == pytest.approx(0.5)
    assert by_column[1]["freq_2"] == pytest.approx(1.0)
    assert by_column[3]["freq_1"] == pytest.approx(0.5)
    assert by_column[3]["freq_2"] == pytest.approx(0.5)


def test_rf_trace_terminal_replays_cached_render_until_ack(monkeypatch):
    now = [30.0]
    manager = JobManager(
        id_factory=lambda: "rf-trace-test-job",
        clock=lambda: now[0],
    )
    db = SimpleNamespace(
        _trees=pd.DataFrame(
            {
                "name": ["run-a/tree-1", "run-a/tree-2", "run-b/tree-1"],
                "file_source": ["a.trees", "a.trees", "b.trees"],
            }
        ),
        flush=lambda: None,
    )
    fake_figure = SimpleNamespace(to_dict=lambda: {"data": [], "layout": {}})
    monkeypatch.setattr(diagnostics, "job_manager", manager)
    monkeypatch.setattr(diagnostics, "add_log", lambda *_a, **_k: None)
    monkeypatch.setattr(
        diagnostics,
        "get_tree_service",
        lambda: SimpleNamespace(db_manager=db),
    )
    monkeypatch.setattr(
        diagnostics,
        "_build_rf_trace_fig",
        lambda *_a, **_k: fake_figure,
    )

    context = diagnostics._RfTraceFinalizationContext(
        selected_matrix="RF_001",
        names=("run-a/tree-1", "run-a/tree-2", "run-b/tree-1"),
        reference_index=0,
        reference_name="run-a/tree-1",
        reference_group="run-a",
        reference_position="first",
        burnin=0,
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        ref = manager.submit(
            executor,
            "rf_trace",
            lambda: {
                "distances": [0, 4, 8],
                "matrix_size": 3,
                "elapsed": 0.01,
            },
            finalizer=partial(
                diagnostics._finalize_rf_trace_job,
                context=context,
            ),
        )
        terminal = _wait_for_terminal(manager, ref)

    assert terminal.state is JobState.SUCCEEDED
    assert terminal.terminal.payload["result_key"] == ref.job_id
    assert "distances" not in terminal.terminal.payload
    cached = state.get_rf_trace_result(ref.job_id)
    assert [row["rf_distance"] for row in cached["records"]] == [4, 8]

    render = _registered_callback(
        "render_rf_trace_terminal_event",
        diagnostics.register_diagnostics_callbacks,
    )
    first_event = job_reconcile._terminal_envelope(
        manager.claim_terminal_delivery(ref)
    )
    now[0] += 1.0
    second_event = job_reconcile._terminal_envelope(
        manager.claim_terminal_delivery(ref)
    )
    first = render(first_event, ref.as_dict())
    second = render(second_event, ref.as_dict())
    assert len(first) == 5
    assert len(first[1]) == 2
    assert first[3] is False
    assert first[4]["delivery_attempt"] == 1
    assert second[4]["delivery_attempt"] == 2

    assert manager.acknowledge(ref, second[4]["terminal_revision"]) is True
    assert manager.snapshot(ref).acknowledged is True


def test_stage_four_submit_callbacks_have_matching_idle_output_shapes():
    rf_submit = _registered_callback(
        "compute_rf_trace",
        diagnostics.register_diagnostics_callbacks,
    )
    clade_submit = _registered_callback(
        "compute_and_plot_clade_frequencies",
        clade_explore.register_clade_explore_callbacks,
    )

    assert len(rf_submit(None, None, None, None, None, None)) == 5
    assert len(clade_submit(None, None, None, [5, 50], False, 50)) == 7


def test_clade_scatter_filter_keeps_only_exclusive_consensus_membership():
    frame = pd.DataFrame(
        [
            {
                "split_id": 0,
                "clade_size": 5,
                "in_consensus_tree_1": True,
                "in_consensus_tree_2": True,
            },
            {
                "split_id": 1,
                "clade_size": 5,
                "in_consensus_tree_1": True,
                "in_consensus_tree_2": False,
            },
            {
                "split_id": 2,
                "clade_size": 8,
                "in_consensus_tree_1": False,
                "in_consensus_tree_2": True,
            },
            {
                "split_id": 3,
                "clade_size": 2,
                "in_consensus_tree_1": True,
                "in_consensus_tree_2": False,
            },
        ]
    )

    unfiltered_membership = clade_explore._filter_clade_frequency_frame(
        frame,
        min_clade_size=5,
        exclusive_only=False,
    )
    exclusive_membership = clade_explore._filter_clade_frequency_frame(
        frame,
        min_clade_size=5,
        exclusive_only=True,
    )
    bounded_membership = clade_explore._filter_clade_frequency_frame(
        frame,
        min_clade_size=5,
        max_clade_size=6,
        exclusive_only=False,
    )

    assert unfiltered_membership["split_id"].tolist() == [0, 1, 2]
    assert exclusive_membership["split_id"].tolist() == [1, 2]
    assert bounded_membership["split_id"].tolist() == [0, 1]


def test_clade_terminal_keeps_rows_server_side_and_keys_click_resolution(
    monkeypatch,
):
    now = [40.0]
    manager = JobManager(
        id_factory=lambda: "clade-test-job",
        clock=lambda: now[0],
    )
    fake_figure = SimpleNamespace(to_dict=lambda: {"data": [], "layout": {}})
    monkeypatch.setattr(clade_explore, "job_manager", manager)
    monkeypatch.setattr(clade_explore, "add_log", lambda *_a, **_k: None)
    monkeypatch.setattr(
        clade_explore,
        "_build_scatter_fig",
        lambda *_a, **_k: fake_figure,
    )

    context = clade_explore._CladeComparisonFinalizationContext(
        source_distmat="RF_001",
        uid_1="uid-a",
        uid_2="uid-b",
        label_1="Consensus A",
        label_2="Consensus B",
        consensus_columns_1=frozenset({2}),
        consensus_columns_2=frozenset({2, 5}),
        min_clade_size=2,
        exclusive_only=False,
    )
    worker_result = {
        "rows": [
            {
                "split_key": (0, 2),
                "column_j": 2,
                "freq_1": 0.8,
                "freq_2": 0.6,
                "clade_size": 2,
            },
            {
                "split_key": (0, 1),
                "column_j": 5,
                "freq_1": 0.0,
                "freq_2": 0.4,
                "clade_size": 2,
            },
        ],
        "leaf_names": ["A", "B", "C"],
        "elapsed": 0.02,
    }
    with ThreadPoolExecutor(max_workers=1) as executor:
        ref = manager.submit(
            executor,
            "clade_compare",
            lambda: worker_result,
            finalizer=partial(
                clade_explore._finalize_clade_comparison_job,
                context=context,
            ),
        )
        terminal = _wait_for_terminal(manager, ref)

    assert terminal.state is JobState.SUCCEEDED
    assert "rows" not in terminal.terminal.payload
    assert "leaf_names" not in terminal.terminal.payload
    resolved = clade_explore._resolved_clade(
        {"result_key": ref.job_id, "split_id": 0},
        expected_pair=("uid-a", "uid-b"),
    )
    assert resolved == {
        "source_distmat": "RF_001",
        "column_j": 2,
        "tip_names": frozenset(("A", "C")),
    }
    assert clade_explore._resolved_clade(
        {"result_key": ref.job_id, "split_id": 0},
        expected_pair=("uid-b", "uid-a"),
    ) is None

    render = _registered_callback(
        "render_clade_frequency_terminal_event",
        clade_explore.register_clade_explore_callbacks,
    )
    first_event = job_reconcile._terminal_envelope(
        manager.claim_terminal_delivery(ref)
    )
    now[0] += 1.0
    second_event = job_reconcile._terminal_envelope(
        manager.claim_terminal_delivery(ref)
    )
    first = render(first_event, ref.as_dict())
    second = render(second_event, ref.as_dict())
    assert len(first) == 6
    assert first[1] == {"result_key": ref.job_id}
    assert len(state.get_clade_frequency_result(ref.job_id)["records"]) == 2
    assert first[2] == {}
    assert first[3] == ref.job_id
    assert first[4] is None
    assert first[5]["delivery_attempt"] == 1
    assert second[5]["delivery_attempt"] == 2

    assert manager.acknowledge(ref, second[5]["terminal_revision"]) is True
    assert manager.snapshot(ref).acknowledged is True


def test_clade_worker_lazy_mode_matches_eager_decoding_and_tip_filter(
    monkeypatch,
    tmp_path,
):
    from treetracer.rf import rf_distance_with_sparse_snapshots_from_newick_iter
    from treetracer.rf.rooted_facts import (
        rooted_facts_from_sparse,
        rooted_facts_npz_payload,
    )
    from treetracer.rf.sparse_snapshots import sparse_snapshot_npz_payload

    names = ["run1/t0", "run1/t1", "run2/t2", "run2/t3"]
    newicks = [
        "((A:1,B:1):1,(C:1,D:1):1):0;",
        "((A:1,B:1):1,(C:1,D:1):1):0;",
        "((A:1,C:1):1,(B:1,D:1):1):0;",
        "(((A:1,B:1):1,C:1):1,D:1):0;",
    ]
    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        names, iter(newicks), [{}], [0] * len(newicks), rooted=True, lengths=True
    )
    facts = rooted_facts_from_sparse(sparse)

    sparse_path = tmp_path / "RF_SPARSE_snapshots.npz"
    rf_path = tmp_path / "RF_ROOTED_snapshots.npz"
    np.savez(sparse_path, **sparse_snapshot_npz_payload(sparse))
    np.savez(rf_path, **rooted_facts_npz_payload(facts))
    cols = list(range(sparse.n_clades))

    for distmat, snap_path in (("RF_SPARSE", sparse_path), ("RF_ROOTED", rf_path)):
        common = dict(
            snapshots_path=str(snap_path),
            columns=cols,
            counts_1=None,
            counts_2=None,
            n_trees_1=0,
            n_trees_2=0,
            tree_names_1=names[:2],
            tree_names_2=names[2:],
            full_distmat_names=names,
            row_indices_1=[0, 1],
            row_indices_2=[2, 3],
        )
        eager = compute_clade_frequencies_worker_entry(**common, include_split_keys=True)
        lazy = compute_clade_frequencies_worker_entry(**common, include_split_keys=False)

        assert len(lazy["rows"]) == len(eager["rows"])
        assert lazy["tip_rows"] == eager["tip_rows"]
        for r_lazy, r_eager in zip(lazy["rows"], eager["rows"]):
            assert r_lazy["split_key"] is None
            for k in (
                "column_j",
                "freq_1",
                "freq_2",
                "clade_size",
                "clade_instability",
                "d_sis",
            ):
                assert r_lazy[k] == r_eager[k]

        monkeypatch.setattr(state, "get_snapshots_path", lambda _name, p=str(snap_path): p)
        leaves = eager["leaf_names"]
        eager_tips = {
            r["column_j"]: frozenset(leaves[i] for i in r["split_key"])
            for r in eager["rows"]
        }
        for col in cols:
            assert (
                clade_explore._decode_clade_tip_names(distmat, col, leaf_names=leaves)
                == eager_tips[col]
            )
            assert clade_explore._decode_clade_tip_names(distmat, col) == eager_tips[col]
        for taxon in leaves:
            expected = {c for c, tips in eager_tips.items() if taxon in tips}
            assert (
                clade_explore._columns_containing_taxon(
                    distmat, cols, taxon, leaf_names=leaves
                )
                == expected
            )
        assert clade_explore._columns_containing_taxon(distmat, cols, "MISSING") == set()
        assert clade_explore._columns_containing_taxon(distmat, [], leaves[0]) == set()

    # End-to-end lazy click decode + lazy tip filter via lightweight result_key store.
    monkeypatch.setattr(state, "get_snapshots_path", lambda _name: str(rf_path))
    monkeypatch.setattr(clade_explore, "add_log", lambda *_a, **_k: None)
    monkeypatch.setattr(
        clade_explore,
        "_build_scatter_fig",
        lambda *_a, **_k: SimpleNamespace(to_dict=lambda: {"data": [], "layout": {}}),
    )
    lazy_rf = compute_clade_frequencies_worker_entry(
        snapshots_path=str(rf_path),
        columns=cols,
        counts_1=None,
        counts_2=None,
        n_trees_1=0,
        n_trees_2=0,
        tree_names_1=names[:2],
        tree_names_2=names[2:],
        full_distmat_names=names,
        row_indices_1=[0, 1],
        row_indices_2=[2, 3],
        include_split_keys=False,
    )
    ctx_obj = clade_explore._CladeComparisonFinalizationContext(
        source_distmat="RF_ROOTED",
        uid_1="u1",
        uid_2="u2",
        label_1="G1",
        label_2="G2",
        consensus_columns_1=frozenset(cols),
        consensus_columns_2=frozenset(cols),
        min_clade_size=2,
        exclusive_only=False,
    )
    ref = clade_explore.JobRef(job_id="lazy-job", kind="clade_compare", generation=1)
    clade_explore._finalize_clade_comparison_job(ref, lazy_rf, context=ctx_obj)
    cached = state.get_clade_frequency_result("lazy-job")
    assert all(entry["tip_names"] is None for entry in cached["resolution"].values())

    # Click resolution lazily decodes and caches tip_names.
    resolved = clade_explore._resolved_clade(
        {"result_key": "lazy-job", "split_id": 0},
        expected_pair=("u1", "u2"),
    )
    assert isinstance(resolved["tip_names"], frozenset)
    assert len(resolved["tip_names"]) >= 2

    # Tip filter uses _columns_containing_taxon without eagerly decoding remaining clades.
    filter_cb = _registered_callback(
        "filter_clade_freq_plot",
        clade_explore.register_clade_explore_callbacks,
    )
    patch, style, banner = filter_cb(
        "clade_size",
        [2, 10],
        [0.0, 1.0],
        False,
        {"taxon": "A", "result_key": "lazy-job"},
        {"result_key": "lazy-job"},
        None,
    )
    assert style == {}
    assert "A" in banner
    assert "A" in cached["tip_filter_cache"]
    assert len(patch.to_plotly_json()) > 0
