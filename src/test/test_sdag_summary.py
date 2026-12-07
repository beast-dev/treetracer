"""Parity and unit tests comparing legacy bitset MrHIPSTR vs. integer-ID sDAG MrHIPSTR."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from treetracer.consensus_tree._subprocess_worker import (
    compute_consensus_tree_worker_entry,
)
from treetracer.consensus_tree.mrhipstr import (
    compute_hipstr_topology,
    compute_mrhipstr_topology,
    serialize_mrhipstr_tree,
)
from treetracer.consensus_tree.rooted_facts import (
    prepare_mrhipstr_inputs_from_rooted_facts,
)
from treetracer.consensus_tree.sdag_summary import (
    SdagCladeAdapter,
    SdagMrHipstrTree,
    aggregate_sdag_selection,
    compute_sdag_hipstr_topology,
    serialize_sdag_mrhipstr_tree,
    summarize_sdag_mrhipstr,
)
from treetracer.db.process_trees import process_nexus_trees_streaming
from treetracer.db.tree_manager import TreeManagerPandas
from treetracer.rf import (
    rf_distance_with_rooted_facts_from_newick_iter,
    rf_distance_with_sparse_snapshots_from_newick_iter,
)
from treetracer.rf.rooted_facts import rooted_facts_npz_payload
from treetracer.rf.sparse_snapshots import sparse_snapshot_npz_payload


SYNTHETIC_TREES = (
    "((A:1.25,B:2.5):3.0,(C:1.5,(D:0.5,E:2.0):1.0):2.5);",
    "(((A:0.75,C:1.25):2.0,B:3.0):1.5,(D:1.0,E:1.5):2.0);",
    "((A:1.25,B:2.5):3.0,(C:1.5,(D:0.5,E:2.0):1.0):2.5);",
    "(A:4.0,(B:3.0,(C:2.0,(D:1.0,E:0.5):0.5):1.0):1.0);",
    "((D:0.8,E:1.2):2.2,((A:1.1,B:0.9):1.4,C:2.3):0.7);",
    "((A:1.0,B:2.0):2.5,((C:1.0,D:1.0):1.5,E:2.5):1.5);",
)
SYNTHETIC_NAMES = tuple(f"t{i}" for i in range(len(SYNTHETIC_TREES)))


@pytest.fixture(scope="module")
def synthetic_v3():
    _, _, facts = rf_distance_with_rooted_facts_from_newick_iter(
        list(SYNTHETIC_NAMES), iter(SYNTHETIC_TREES), [{}], [0] * len(SYNTHETIC_TREES)
    )
    return facts


def _legacy_mrhipstr(v3_facts, rows, **ser_kw):
    inputs = prepare_mrhipstr_inputs_from_rooted_facts(v3_facts, rows)
    topo = compute_mrhipstr_topology(
        catalog=inputs.catalog,
        snapshot_counts=inputs.snapshot_counts,
        source_summary=inputs.source_summary,
    )
    return serialize_mrhipstr_tree(
        topology=topo,
        catalog=inputs.catalog,
        snapshot_counts=inputs.snapshot_counts,
        source_summary=inputs.source_summary,
        **ser_kw,
    )


def _assert_matches_legacy(legacy, sdag):
    t_old, t_new = legacy.topology, sdag.topology
    assert t_new.majority_clade_count == t_old.majority_clade_count
    assert math.isclose(t_new.objective_score, t_old.objective_score, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(t_new.log_clade_credibility, t_old.log_clade_credibility, rel_tol=1e-12, abs_tol=1e-12)
    assert sdag.negative_branch_count == legacy.negative_branch_count
    assert t_new.cols_in_consensus_tree == t_old.cols_in_consensus_tree
    assert sdag.newick == legacy.newick
    assert sdag.tree_line == legacy.tree_line
    assert sdag.nexus_bytes == legacy.nexus_bytes


@pytest.mark.parametrize(
    "selected_rows",
    [
        list(range(len(SYNTHETIC_TREES))),
        [5, 1, 3, 0],  # non-sorted subset (checks height-sum ordering parity)
        [0, 1],        # exact 50/50 split frequency ties
    ],
)
def test_sdag_mrhipstr_matches_legacy_character_for_character(synthetic_v3, selected_rows):
    legacy = _legacy_mrhipstr(synthetic_v3, selected_rows)
    sdag = summarize_sdag_mrhipstr(synthetic_v3, selected_rows)
    assert isinstance(sdag, SdagMrHipstrTree)
    _assert_matches_legacy(legacy, sdag)

    # Also verify HIPSTR (majority_rule=False) topology & score parity.
    leg_in = prepare_mrhipstr_inputs_from_rooted_facts(synthetic_v3, selected_rows)
    leg_hip = compute_hipstr_topology(
        catalog=leg_in.catalog,
        snapshot_counts=leg_in.snapshot_counts,
        source_summary=leg_in.source_summary,
        majority_rule=False,
    )
    sdag_hip = compute_sdag_hipstr_topology(
        facts=synthetic_v3,
        summary=aggregate_sdag_selection(synthetic_v3, selected_rows),
        majority_rule=False,
    )
    assert math.isclose(sdag_hip.objective_score, leg_hip.objective_score, rel_tol=1e-12, abs_tol=1e-12)
    assert sdag_hip.cols_in_consensus_tree == leg_hip.cols_in_consensus_tree


def test_sdag_mrhipstr_exact_tie_breaking_matches_legacy():
    tie_trees = (
        "((A:1.0,B:1.0):1.0,(C:1.0,D:1.0):1.0);",
        "((A:1.0,C:1.0):1.0,(B:1.0,D:1.0):1.0);",
        "((A:1.0,D:1.0):1.0,(B:1.0,C:1.0):1.0);",
    )
    _, _, v3 = rf_distance_with_rooted_facts_from_newick_iter(
        ["t0", "t1", "t2"], iter(tie_trees), [{}], [0, 0, 0]
    )
    _assert_matches_legacy(_legacy_mrhipstr(v3, [0, 1, 2]), summarize_sdag_mrhipstr(v3, [0, 1, 2]))


def test_sdag_mrhipstr_with_translate_map_preamble_and_two_taxa():
    tmap = {"1": "Alpha", "2": "Beta"}
    preamble = b"#NEXUS\nBegin trees;\n"
    _, _, v3 = rf_distance_with_rooted_facts_from_newick_iter(
        ["t0", "t1"], iter(["(1:1.5,2:2.5);", "(1:3.0,2:1.0);"]), [tmap], [0, 0]
    )
    kw = dict(canonical_translate=tmap, nexus_preamble=preamble)
    _assert_matches_legacy(_legacy_mrhipstr(v3, [0, 1], **kw), summarize_sdag_mrhipstr(v3, [0, 1], **kw))


def test_sdag_progress_callbacks_and_custom_clade_adapter(synthetic_v3):
    agg_p, dp_p = [], []
    rows = list(range(len(SYNTHETIC_TREES)))
    summary = aggregate_sdag_selection(synthetic_v3, rows, chunk_rows=2, progress=agg_p.append)
    topo = compute_sdag_hipstr_topology(facts=synthetic_v3, summary=summary, progress=dp_p.append)
    tree = serialize_sdag_mrhipstr_tree(topology=topo, summary=summary)
    assert agg_p == [0.0, 2 / 6, 4 / 6]
    assert dp_p[0] == 0.0 and dp_p == sorted(dp_p)

    # Representation-agnostic duck-typed facts object + custom adapter (no packed_clades attr).
    packed, n_taxa = synthetic_v3.packed_clades, synthetic_v3.n_taxa
    duck_facts = SimpleNamespace(**{
        k: getattr(synthetic_v3, k)
        for k in (
            "n_trees", "n_taxa", "n_clades", "root_column", "nodes_per_tree",
            "n_observed_splits", "leaf_names", "clade_columns", "node_heights",
            "root_heights", "split_ids", "split_table",
        )
    })
    adapter = SdagCladeAdapter(
        tip_taxon_by_col=lambda cols: {
            int(c): int(np.flatnonzero(np.unpackbits(packed[c], bitorder="little")[:n_taxa])[0])
            for c in cols.tolist()
        },
        split_tie_key=lambda l, r: tuple(sorted((
            int.from_bytes(packed[l].tobytes(), "little"),
            int.from_bytes(packed[r].tobytes(), "little"),
        ))),
    )
    assert summarize_sdag_mrhipstr(duck_facts, rows, adapter=adapter).nexus_bytes == tree.nexus_bytes


@pytest.mark.integration
def test_sdag_mrhipstr_matches_legacy_on_real_100_tree_beast_fixture(parsed_full):
    tmap, names, newicks = parsed_full
    _, _, v3 = rf_distance_with_rooted_facts_from_newick_iter(
        names, iter(newicks), [tmap], [0] * len(names)
    )
    for rows in (list(range(len(names))), [95, 12, 44, 3, 77, 18, 60, 2, 51, 88, 29, 64, 7, 33, 99]):
        _assert_matches_legacy(
            _legacy_mrhipstr(v3, rows, canonical_translate=tmap),
            summarize_sdag_mrhipstr(v3, rows, canonical_translate=tmap),
        )


@pytest.mark.integration
def test_consensus_worker_sdag_rooted_facts_matches_sparse_legacy(tmp_path, trees_path, parsed_full):
    tmap, _, newicks = parsed_full
    manager = TreeManagerPandas()
    process_nexus_trees_streaming(str(trees_path), manager, file_source="test.trees")
    manager.flush()
    cols = ["name", "file_source", "newick_offset", "newick_length", "line_offset", "line_length", "metadata"]
    records = manager._trees[cols].to_dict("records")
    for rec in records:
        for f in ("newick_offset", "newick_length", "line_offset", "line_length"):
            rec[f] = int(rec[f])
    full_names = [r["name"] for r in records]
    translate, preamble = manager.get_translate_map("test.trees"), manager._source_preambles["test.trees"]

    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        full_names, iter(newicks), [tmap], [0] * len(newicks), rooted=True
    )
    _, _, facts = rf_distance_with_rooted_facts_from_newick_iter(
        full_names, iter(newicks), [tmap], [0] * len(newicks)
    )
    sparse_path, facts_path = tmp_path / "sparse.npz", tmp_path / "facts.npz"
    np.savez(sparse_path, **sparse_snapshot_npz_payload(sparse))
    np.savez(facts_path, **rooted_facts_npz_payload(facts))

    rows = [95, 12, 44, 3, 77, 18, 60, 2, 51, 88]
    common = dict(
        matched_records=[records[i] for i in rows],
        source_distmat="RF_TEST",
        full_distmat_names=full_names,
        translate_maps={"test.trees": translate},
        source_file_paths={"test.trees": str(trees_path)},
        source_preambles={"test.trees": preamble},
        is_rooted=True,
        summary_method="mrhipstr",
    )
    legacy_res = compute_consensus_tree_worker_entry(snapshots_path=str(sparse_path), **common)
    sdag_res = compute_consensus_tree_worker_entry(snapshots_path=str(facts_path), **common)
    legacy_facts_tree = _legacy_mrhipstr(facts, rows, canonical_translate=translate, nexus_preamble=preamble)

    assert sdag_res["snapshot_input_mode"] == "rooted_facts"
    assert sdag_res["mrhipstr_profile"]["input_mode"] == "rooted_facts"
    assert sdag_res["mrhipstr_profile"]["clade_collection_seconds"] == 0.0
    assert sdag_res["nexus_bytes"] == legacy_facts_tree.nexus_bytes
    assert sdag_res["cols_in_consensus_tree"] == legacy_res["cols_in_consensus_tree"]
    assert sdag_res["majority_clade_count"] == legacy_res["majority_clade_count"]
    assert sdag_res["negative_branch_count"] == legacy_res["negative_branch_count"]
    assert sdag_res["minimum_branch_length"] == pytest.approx(legacy_res["minimum_branch_length"], rel=1e-5, abs=1e-5)
    assert sdag_res["log_clade_credibility"] == pytest.approx(legacy_res["log_clade_credibility"], rel=1e-12, abs=1e-12)
    np.testing.assert_array_equal(sdag_res["counts"], legacy_res["counts"])
    for key, expected in legacy_res["mrhipstr_statistics"].items():
        got = sdag_res["mrhipstr_statistics"][key]
        if key == "topology_seconds":
            assert got >= 0.0
        elif isinstance(expected, float):
            assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)
        else:
            assert got == expected
