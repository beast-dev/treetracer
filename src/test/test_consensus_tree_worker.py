"""Worker-level coverage for MCC and synthetic MrHIPSTR summaries."""

from __future__ import annotations

import json
import time

import dendropy
import numpy as np
import pytest

from treetracer.consensus_tree._subprocess_worker import (
    _progress_reporter,
    compute_consensus_tree_worker_entry,
)
from treetracer.db.process_trees import process_nexus_trees_streaming
from treetracer.db.tree_manager import TreeManagerPandas
from treetracer.rf import (
    rf_distance_with_sparse_snapshots_from_newick_iter,
)
from treetracer.rf.sparse_snapshots import (
    dense_presence_from_sparse,
    sparse_snapshot_npz_payload,
)


_RESULT_KEYS = {
    "nexus_bytes",
    "summary_method",
    "height_method",
    "consensus_tree_row",
    "summary_tree_name",
    "log_clade_credibility",
    "majority_clade_count",
    "counts",
    "cols_in_consensus_tree",
    "negative_branch_count",
    "minimum_branch_length",
    "mcc_statistics",
    "mrhipstr_statistics",
    "mrhipstr_profile",
    "snapshot_input_mode",
    "missing_taxa",
}


def _build_worker_inputs(tmp_path, *, rooted=True):
    source = "posterior.trees"
    translate = {
        "1": "Taxon A",
        "2": "Taxon B",
        "3": "Taxon C",
        "4": "Taxon D",
    }
    preamble = (
        b"#NEXUS\n\nBegin trees;\n"
        b"    Translate\n"
        b"        1 'Taxon A',\n"
        b"        2 'Taxon B',\n"
        b"        3 'Taxon C',\n"
        b"        4 'Taxon D'\n"
        b"    ;\n"
    )
    newicks = [
        "((1:1,2:1):1,(3:1,4:1):1):0;",
        "((1:1,2:1):1,(3:1,4:1):1):0;",
        "((1:1,3:1):1,(2:1,4:1):1):0;",
    ]
    names = [f"posterior/STATE_{index}" for index in range(len(newicks))]

    payload = bytearray(preamble)
    records = []
    for index, (name, newick) in enumerate(zip(names, newicks, strict=True)):
        local_name = name.split("/", 1)[1]
        prefix = f"tree {local_name} [&lnP={-10.0 - index}] = ".encode()
        body = f"[&R] {newick}".encode()
        line = prefix + body + b"\n"
        line_offset = len(payload)
        payload.extend(line)
        records.append(
            {
                "name": name,
                "file_source": source,
                "newick_offset": line_offset + len(prefix),
                "newick_length": len(body),
                "line_offset": line_offset,
                "line_length": len(line),
                "metadata": {"lnP": -10.0 - index},
            }
        )
    payload.extend(b"End;\n")

    source_path = tmp_path / source
    source_path.write_bytes(payload)

    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        names,
        iter(newicks),
        [translate],
        [0] * len(newicks),
        rooted=rooted,
    )
    presence = dense_presence_from_sparse(sparse)
    snapshot_path = tmp_path / f"RF_TEST_{rooted}_snapshots.npz"
    np.savez(snapshot_path, **sparse_snapshot_npz_payload(sparse))

    return {
        "matched_records": records,
        "source_distmat": "RF_TEST",
        "snapshots_path": str(snapshot_path),
        "full_distmat_names": names,
        "translate_maps": {source: translate},
        "source_file_paths": {source: str(source_path)},
        "source_preambles": {source: preamble},
        "is_rooted": rooted,
    }, presence


def _parse_nexus_tree(nexus_bytes):
    return dendropy.Tree.get(
        data=nexus_bytes.decode("utf-8"),
        schema="nexus",
        preserve_underscores=True,
    )


def test_progress_reporter_scales_loop_fractions_and_throttles(tmp_path):
    progress_path = tmp_path / "consensus.progress"

    def written_fraction():
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        return data["fraction"]

    progress = _progress_reporter(str(progress_path))(0.2, 0.6, "Step…")
    assert written_fraction() == 0.2
    progress(0.5)  # Within 100 ms of the step's own write, so skipped.
    assert written_fraction() == 0.2
    time.sleep(0.11)
    progress(0.5)
    assert written_fraction() == pytest.approx(0.4)

    _progress_reporter(None)(0.0, 1.0, "No file")(0.5)  # Writes nothing.


@pytest.mark.parametrize(
    ("summary_method", "last_step"),
    [("mrhipstr", 0.8), ("mcc", 0.9)],
)
def test_worker_leaves_its_last_step_in_the_progress_file(
    tmp_path,
    summary_method,
    last_step,
):
    kwargs, _ = _build_worker_inputs(tmp_path)
    progress_path = tmp_path / "consensus.progress"

    compute_consensus_tree_worker_entry(
        **kwargs,
        summary_method=summary_method,
        progress_path=str(progress_path),
    )

    assert json.loads(progress_path.read_text(encoding="utf-8")) == {
        "fraction": last_step,
        "phase": "computing",
        "label": "Writing summary tree…",
    }


def test_worker_explicit_method_preserves_mcc_path(tmp_path):
    kwargs, presence = _build_worker_inputs(tmp_path)

    result = compute_consensus_tree_worker_entry(
        **kwargs,
        summary_method="mcc",
    )

    assert set(result) == _RESULT_KEYS
    assert result["summary_method"] == "mcc"
    assert result["height_method"] == "sampled"
    assert result["consensus_tree_row"] in kwargs["matched_records"]
    assert result["summary_tree_name"] == result["consensus_tree_row"]["name"]
    assert result["majority_clade_count"] is None
    assert result["negative_branch_count"] == 0
    assert result["minimum_branch_length"] is None
    mcc_statistics = result["mcc_statistics"]
    assert mcc_statistics == {
        "total_trees": 3,
        "best_tree_number": 1,
        "number_of_clades": 3,
        "lowest_clade_credibility": pytest.approx(2 / 3),
        "mean_clade_credibility": pytest.approx(7 / 9),
        "median_clade_credibility": pytest.approx(2 / 3),
        "clades_with_credibility_1": 1,
        "clades_with_credibility_gt_0_99": 1,
        "clades_with_credibility_gt_0_95": 1,
        "clades_with_credibility_gt_0_5": 3,
        "majority_clades_in_all_trees": 3,
    }
    assert result["mrhipstr_statistics"] is None
    assert result["mrhipstr_profile"] is None
    assert result["snapshot_input_mode"] == "sparse"
    counts = presence.sum(axis=0)
    frequencies = counts.astype(np.float64) / np.float64(len(presence))
    expected_score = float(
        presence[0].astype(np.float64)
        @ np.log(np.where(counts > 0, frequencies, np.float64(1.0)))
    )
    assert result["log_clade_credibility"] == expected_score
    assert f"lnCladeCred={expected_score:.17g}".encode() in result[
        "nexus_bytes"
    ]
    np.testing.assert_array_equal(result["counts"], presence.sum(axis=0))
    tree = _parse_nexus_tree(result["nexus_bytes"])
    assert {taxon.label for taxon in tree.taxon_namespace} == set(
        kwargs["translate_maps"]["posterior.trees"].values()
    )


def test_worker_reports_mcc_tree_number_in_full_source_order(tmp_path):
    kwargs, _ = _build_worker_inputs(tmp_path)
    kwargs["matched_records"] = kwargs["matched_records"][1:]

    result = compute_consensus_tree_worker_entry(
        **kwargs,
        summary_method="mcc",
    )

    assert result["summary_tree_name"] == "posterior/STATE_1"
    assert result["mcc_statistics"]["total_trees"] == 2
    assert result["mcc_statistics"]["best_tree_number"] == 2


def test_worker_midpoint_roots_unrooted_mcc_output(tmp_path):
    kwargs, _ = _build_worker_inputs(tmp_path, rooted=False)

    result = compute_consensus_tree_worker_entry(
        **kwargs,
        summary_method="mcc",
    )

    assert result["summary_method"] == "mcc"
    assert b"= [&R]" in result["nexus_bytes"]
    assert _parse_nexus_tree(result["nexus_bytes"]).is_rooted


def test_worker_defaults_to_synthetic_mean_height_mrhipstr_tree(tmp_path):
    kwargs, presence = _build_worker_inputs(tmp_path)

    result = compute_consensus_tree_worker_entry(**kwargs)

    assert set(result) == _RESULT_KEYS
    assert result["summary_method"] == "mrhipstr"
    assert result["height_method"] == "mean"
    assert result["snapshot_input_mode"] == "sparse"
    assert result["consensus_tree_row"] is None
    assert result["summary_tree_name"] == "MrHIPSTR"
    assert result["majority_clade_count"] == 2
    assert result["negative_branch_count"] == 0
    assert result["minimum_branch_length"] == pytest.approx(1.0)
    assert result["mcc_statistics"] is None
    mrhipstr_statistics = result["mrhipstr_statistics"]
    assert mrhipstr_statistics["total_trees"] == 3
    assert mrhipstr_statistics["n_tips"] == 4
    assert mrhipstr_statistics["total_unique_clades"] == 5
    assert mrhipstr_statistics["clades_in_more_than_one_tree"] == 3
    assert mrhipstr_statistics["topology_seconds"] >= 0.0
    assert mrhipstr_statistics["lowest_clade_credibility"] == pytest.approx(
        2 / 3
    )
    assert mrhipstr_statistics["mean_clade_credibility"] == pytest.approx(
        7 / 9
    )
    assert mrhipstr_statistics["median_clade_credibility"] == pytest.approx(
        2 / 3
    )
    assert mrhipstr_statistics["clades_with_credibility_1"] == 1
    assert mrhipstr_statistics["clades_with_credibility_gt_0_99"] == 1
    assert mrhipstr_statistics["clades_with_credibility_gt_0_95"] == 1
    assert mrhipstr_statistics["clades_with_credibility_gt_0_5"] == 3
    profile = result["mrhipstr_profile"]
    assert set(profile) == {
        "input_mode",
        "worker_started_wall_time",
        "worker_setup_seconds",
        "taxon_alignment_seconds",
        "snapshot_selection_seconds",
        "clade_collection_seconds",
        "source_tree_ingestion_seconds",
        "topology_search_seconds",
        "nexus_serialization_seconds",
        "nexus_created_wall_time",
        "statistics_seconds",
        "worker_unattributed_seconds",
        "worker_total_seconds",
        "worker_finished_wall_time",
    }
    assert profile["input_mode"] == "sparse_snapshot"
    duration_keys = {
        key for key in profile if key.endswith("_seconds")
    }
    assert all(profile[key] >= 0.0 for key in duration_keys)
    assert profile["topology_search_seconds"] == pytest.approx(
        mrhipstr_statistics["topology_seconds"]
    )
    assert profile["worker_finished_wall_time"] >= profile[
        "worker_started_wall_time"
    ]
    assert profile["worker_started_wall_time"] <= profile[
        "nexus_created_wall_time"
    ] <= profile["worker_finished_wall_time"]
    measured_worker_total = sum(
        profile[key]
        for key in duration_keys
        if key != "worker_total_seconds"
    )
    assert measured_worker_total == pytest.approx(
        profile["worker_total_seconds"]
    )
    np.testing.assert_array_equal(result["counts"], presence.sum(axis=0))
    assert result["cols_in_consensus_tree"]
    assert b"summaryMethod=MrHIPSTR" in result["nexus_bytes"]
    tree = _parse_nexus_tree(result["nexus_bytes"])
    assert tree.is_rooted
    assert {taxon.label for taxon in tree.taxon_namespace} == set(
        kwargs["translate_maps"]["posterior.trees"].values()
    )


def test_worker_rejects_mrhipstr_for_unrooted_snapshot(tmp_path):
    kwargs, _ = _build_worker_inputs(tmp_path, rooted=False)

    with pytest.raises(ValueError, match="requires a rooted RF snapshot"):
        compute_consensus_tree_worker_entry(
            **kwargs,
            summary_method="mrhipstr",
        )


def test_worker_rejects_dense_only_snapshot(tmp_path):
    kwargs, presence = _build_worker_inputs(tmp_path)
    incomplete_path = tmp_path / "incomplete_snapshots.npz"
    np.savez(incomplete_path, presence=presence)
    kwargs["snapshots_path"] = str(incomplete_path)

    with pytest.raises(
        ValueError,
        match="requires a sparse RF snapshot",
    ):
        compute_consensus_tree_worker_entry(
            **kwargs,
            summary_method="mrhipstr",
        )


@pytest.mark.integration
def test_mrhipstr_worker_round_trips_repository_fixture(
    tmp_path,
    trees_path,
    parsed_full,
):
    translate, _, newicks = parsed_full
    manager = TreeManagerPandas()
    process_nexus_trees_streaming(
        str(trees_path),
        manager,
        file_source="test.trees",
    )
    manager.flush()
    matched_records = manager._trees[[
        "name",
        "file_source",
        "newick_offset",
        "newick_length",
        "line_offset",
        "line_length",
        "metadata",
    ]].to_dict("records")
    for record in matched_records:
        for field in (
            "newick_offset",
            "newick_length",
            "line_offset",
            "line_length",
        ):
            record[field] = int(record[field])

    full_names = [record["name"] for record in matched_records]
    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        full_names,
        iter(newicks),
        [translate],
        [0] * len(newicks),
        rooted=True,
    )
    snapshot_path = tmp_path / "RF_FIXTURE_snapshots.npz"
    np.savez(snapshot_path, **sparse_snapshot_npz_payload(sparse))

    result = compute_consensus_tree_worker_entry(
        matched_records=matched_records,
        source_distmat="RF_FIXTURE",
        snapshots_path=str(snapshot_path),
        full_distmat_names=full_names,
        translate_maps={"test.trees": manager.get_translate_map("test.trees")},
        source_file_paths={"test.trees": str(trees_path)},
        source_preambles={
            "test.trees": manager._source_preambles["test.trees"]
        },
        is_rooted=True,
        summary_method="mrhipstr",
    )

    tree = _parse_nexus_tree(result["nexus_bytes"])
    assert result["consensus_tree_row"] is None
    assert result["summary_method"] == "mrhipstr"
    assert len(tree.taxon_namespace) == len(sparse.leaf_names)
    assert len(result["cols_in_consensus_tree"]) == (
        2 * len(sparse.leaf_names) - 2
    )


def test_include_counts_false_omits_counts_with_exact_parity_across_paths(tmp_path):
    from treetracer.clade_freq._subprocess_worker import (
        compute_clade_frequencies_worker_entry,
    )
    from treetracer.rf.rooted_facts import (
        rooted_facts_from_sparse,
        rooted_facts_npz_payload,
    )

    kwargs_sparse, _ = _build_worker_inputs(tmp_path, rooted=True)
    newicks = [
        "((1:1,2:1):1,(3:1,4:1):1):0;",
        "((1:1,2:1):1,(3:1,4:1):1):0;",
        "((1:1,3:1):1,(2:1,4:1):1):0;",
    ]
    translate = kwargs_sparse["translate_maps"]["posterior.trees"]
    _, _, sparse_bl = rf_distance_with_sparse_snapshots_from_newick_iter(
        kwargs_sparse["full_distmat_names"],
        iter(newicks),
        [translate],
        [0] * len(newicks),
        rooted=True,
        lengths=True,
    )
    rooted_facts = rooted_facts_from_sparse(sparse_bl)
    rf_snap_path = tmp_path / "RF_ROOTED_FACTS_snapshots.npz"
    np.savez(rf_snap_path, **rooted_facts_npz_payload(rooted_facts))
    kwargs_rf = {**kwargs_sparse, "snapshots_path": str(rf_snap_path)}

    mr_rf = compute_consensus_tree_worker_entry(**kwargs_rf, summary_method="mrhipstr")
    mr_sp = compute_consensus_tree_worker_entry(**kwargs_sparse, summary_method="mrhipstr")
    mcc_rf = compute_consensus_tree_worker_entry(**kwargs_rf, summary_method="mcc")
    assert mr_rf["counts"].dtype == np.int32
    assert mcc_rf["counts"].dtype == np.int32

    for method, kw, ref in (
        ("mrhipstr", kwargs_rf, mr_rf),
        ("mrhipstr", kwargs_sparse, mr_sp),
        ("mcc", kwargs_rf, mcc_rf),
    ):
        no_counts = compute_consensus_tree_worker_entry(
            **kw, summary_method=method, include_counts=False
        )
        assert set(no_counts) == _RESULT_KEYS
        assert no_counts["counts"] is None
        for field in (
            "nexus_bytes",
            "summary_method",
            "height_method",
            "summary_tree_name",
            "log_clade_credibility",
            "majority_clade_count",
            "cols_in_consensus_tree",
            "negative_branch_count",
            "minimum_branch_length",
            "mcc_statistics",
            "snapshot_input_mode",
            "missing_taxa",
        ):
            assert no_counts[field] == ref[field]
        if ref["mrhipstr_statistics"] is not None:
            for k, v in ref["mrhipstr_statistics"].items():
                if k != "topology_seconds":
                    assert no_counts["mrhipstr_statistics"][k] == v

    # Parity between cached-counts Compare and on-demand Compare (counts=None).
    cols = sorted(mr_rf["cols_in_consensus_tree"])
    full_names = kwargs_rf["full_distmat_names"]
    cached_cmp = compute_clade_frequencies_worker_entry(
        snapshots_path=str(rf_snap_path),
        columns=cols,
        counts_1=mr_rf["counts"][cols].tolist(),
        counts_2=mr_rf["counts"][cols].tolist(),
        n_trees_1=len(full_names),
        n_trees_2=len(full_names),
        row_indices_1=[0, 1, 2],
        row_indices_2=[0, 1, 2],
    )
    ondemand_cmp = compute_clade_frequencies_worker_entry(
        snapshots_path=str(rf_snap_path),
        columns=cols,
        counts_1=None,
        counts_2=None,
        n_trees_1=0,
        n_trees_2=0,
        tree_names_1=full_names,
        tree_names_2=full_names,
        full_distmat_names=full_names,
        row_indices_1=[0, 1, 2],
        row_indices_2=[0, 1, 2],
    )
    for key in ("n_trees_1", "n_trees_2", "leaf_names", "has_instability", "rows", "tip_rows"):
        assert ondemand_cmp[key] == cached_cmp[key]
