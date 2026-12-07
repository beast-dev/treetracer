"""Parity and unit tests comparing legacy bitset MrHIPSTR vs. modular sDAG MrHIPSTR."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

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
    compare_mrhipstr_trees,
    compute_sdag_hipstr_topology,
    compute_sdag_mrhipstr_topology,
    serialize_sdag_mrhipstr_tree,
    summarize_sdag_mrhipstr,
)
from treetracer.rf import rf_distance_with_rooted_facts_from_newick_iter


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
        list(SYNTHETIC_NAMES),
        iter(SYNTHETIC_TREES),
        [{}],
        [0] * len(SYNTHETIC_TREES),
    )
    return facts


def _legacy_mrhipstr(
    v3_facts,
    rows,
    *,
    canonical_translate=None,
    nexus_preamble=None,
    tree_name="MrHIPSTR",
):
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
        canonical_translate=canonical_translate,
        nexus_preamble=nexus_preamble,
        tree_name=tree_name,
    )


@pytest.mark.parametrize(
    "selected_rows",
    [
        list(range(len(SYNTHETIC_TREES))),
        [5, 1, 3, 0],  # non-sorted subset (checks height-sum ordering parity)
        [0, 1],        # exact 50/50 split frequency ties
    ],
)
def test_sdag_mrhipstr_matches_legacy_character_for_character(
    synthetic_v3, selected_rows
):
    legacy = _legacy_mrhipstr(synthetic_v3, selected_rows)
    sdag = summarize_sdag_mrhipstr(synthetic_v3, selected_rows)

    assert isinstance(sdag, SdagMrHipstrTree)
    compare_mrhipstr_trees(legacy, sdag)

    # Also verify HIPSTR (majority_rule=False) topology & score parity.
    legacy_in = prepare_mrhipstr_inputs_from_rooted_facts(synthetic_v3, selected_rows)
    legacy_hip = compute_hipstr_topology(
        catalog=legacy_in.catalog,
        snapshot_counts=legacy_in.snapshot_counts,
        source_summary=legacy_in.source_summary,
        majority_rule=False,
    )
    sdag_summary = aggregate_sdag_selection(synthetic_v3, selected_rows)
    sdag_hip = compute_sdag_hipstr_topology(
        facts=synthetic_v3, summary=sdag_summary, majority_rule=False
    )
    assert math.isclose(
        sdag_hip.objective_score,
        legacy_hip.objective_score,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert sdag_hip.cols_in_consensus_tree == legacy_hip.cols_in_consensus_tree


def test_sdag_mrhipstr_exact_tie_breaking_matches_legacy():
    """Three equally frequent distinct rooted topologies force exact DP score ties."""
    tie_trees = (
        "((A:1.0,B:1.0):1.0,(C:1.0,D:1.0):1.0);",
        "((A:1.0,C:1.0):1.0,(B:1.0,D:1.0):1.0);",
        "((A:1.0,D:1.0):1.0,(B:1.0,C:1.0):1.0);",
    )
    names = ("t0", "t1", "t2")
    _, _, v3 = rf_distance_with_rooted_facts_from_newick_iter(
        list(names), iter(tie_trees), [{}], [0, 0, 0]
    )

    legacy = _legacy_mrhipstr(v3, [0, 1, 2])
    sdag = summarize_sdag_mrhipstr(v3, [0, 1, 2])
    compare_mrhipstr_trees(legacy, sdag)


def test_sdag_mrhipstr_with_translate_map_preamble_and_two_taxa():
    trees = ("(1:1.5,2:2.5);", "(1:3.0,2:1.0);")
    tmap = {"1": "Alpha", "2": "Beta"}
    preamble = b"#NEXUS\nBegin trees;\n"
    names = ("t0", "t1")
    _, _, v3 = rf_distance_with_rooted_facts_from_newick_iter(
        list(names), iter(trees), [tmap], [0, 0]
    )

    legacy = _legacy_mrhipstr(
        v3, [0, 1], canonical_translate=tmap, nexus_preamble=preamble
    )
    sdag = summarize_sdag_mrhipstr(
        v3, [0, 1], canonical_translate=tmap, nexus_preamble=preamble
    )
    compare_mrhipstr_trees(legacy, sdag)


def test_sdag_progress_callbacks_and_custom_clade_adapter(synthetic_v3):
    agg_progress: list[float] = []
    dp_progress: list[float] = []
    rows = list(range(len(SYNTHETIC_TREES)))

    summary = aggregate_sdag_selection(
        synthetic_v3, rows, chunk_rows=2, progress=agg_progress.append
    )
    topo = compute_sdag_mrhipstr_topology(
        facts=synthetic_v3, summary=summary, progress=dp_progress.append
    )
    tree = serialize_sdag_mrhipstr_tree(topology=topo, summary=summary)
    assert agg_progress == [0.0, 2 / 6, 4 / 6]
    assert dp_progress[0] == 0.0 and dp_progress == sorted(dp_progress)

    # Verify a representation-agnostic duck-typed facts object + custom adapter
    # (mirrors how future CladeRefRootedFacts plugs in without packed_clades).
    packed = synthetic_v3.packed_clades
    n_taxa = synthetic_v3.n_taxa
    duck_facts = SimpleNamespace(
        n_trees=synthetic_v3.n_trees,
        n_taxa=n_taxa,
        n_clades=synthetic_v3.n_clades,
        root_column=synthetic_v3.root_column,
        nodes_per_tree=synthetic_v3.nodes_per_tree,
        n_observed_splits=synthetic_v3.n_observed_splits,
        leaf_names=synthetic_v3.leaf_names,
        clade_columns=synthetic_v3.clade_columns,
        node_heights=synthetic_v3.node_heights,
        root_heights=synthetic_v3.root_heights,
        split_ids=synthetic_v3.split_ids,
        split_table=synthetic_v3.split_table,
    )
    custom_adapter = SdagCladeAdapter(
        tip_taxon_by_col=lambda tip_cols: {
            int(c): int(
                np.flatnonzero(
                    np.unpackbits(packed[c], bitorder="little")[:n_taxa]
                )[0]
            )
            for c in tip_cols.tolist()
        },
        split_tie_key=lambda l, r: tuple(
            sorted(
                (
                    int.from_bytes(packed[l].tobytes(), "little"),
                    int.from_bytes(packed[r].tobytes(), "little"),
                )
            )
        ),
    )
    duck_tree = summarize_sdag_mrhipstr(duck_facts, rows, adapter=custom_adapter)
    assert duck_tree.nexus_bytes == tree.nexus_bytes


@pytest.mark.integration
def test_sdag_mrhipstr_matches_legacy_on_real_100_tree_beast_fixture(parsed_full):
    tmap, names, newicks = parsed_full
    _, _, v3 = rf_distance_with_rooted_facts_from_newick_iter(
        names, iter(newicks), [tmap], [0] * len(names)
    )

    selections = [
        list(range(len(names))),
        [95, 12, 44, 3, 77, 18, 60, 2, 51, 88, 29, 64, 7, 33, 99],
    ]
    for rows in selections:
        legacy_tree = _legacy_mrhipstr(v3, rows, canonical_translate=tmap)
        sdag_tree = summarize_sdag_mrhipstr(v3, rows, canonical_translate=tmap)
        compare_mrhipstr_trees(legacy_tree, sdag_tree)


@pytest.mark.integration
def test_consensus_worker_sdag_rooted_facts_matches_sparse_legacy(
    tmp_path, trees_path, parsed_full
):
    from treetracer.consensus_tree._subprocess_worker import (
        compute_consensus_tree_worker_entry,
    )
    from treetracer.db.process_trees import process_nexus_trees_streaming
    from treetracer.db.tree_manager import TreeManagerPandas
    from treetracer.rf import rf_distance_with_sparse_snapshots_from_newick_iter
    from treetracer.rf.rooted_facts import rooted_facts_npz_payload
    from treetracer.rf.sparse_snapshots import sparse_snapshot_npz_payload

    tmap, _, newicks = parsed_full
    manager = TreeManagerPandas()
    process_nexus_trees_streaming(str(trees_path), manager, file_source="test.trees")
    manager.flush()
    records = manager._trees[
        [
            "name",
            "file_source",
            "newick_offset",
            "newick_length",
            "line_offset",
            "line_length",
            "metadata",
        ]
    ].to_dict("records")
    for rec in records:
        for field in ("newick_offset", "newick_length", "line_offset", "line_length"):
            rec[field] = int(rec[field])
    full_names = [rec["name"] for rec in records]
    translate = manager.get_translate_map("test.trees")
    preamble = manager._source_preambles["test.trees"]

    _, _, sparse = rf_distance_with_sparse_snapshots_from_newick_iter(
        full_names, iter(newicks), [tmap], [0] * len(newicks), rooted=True
    )
    _, _, facts = rf_distance_with_rooted_facts_from_newick_iter(
        full_names, iter(newicks), [tmap], [0] * len(newicks)
    )
    sparse_path = tmp_path / "sparse.npz"
    facts_path = tmp_path / "facts.npz"
    np.savez(sparse_path, **sparse_snapshot_npz_payload(sparse))
    np.savez(facts_path, **rooted_facts_npz_payload(facts))

    rows = [95, 12, 44, 3, 77, 18, 60, 2, 51, 88]
    subset = [records[i] for i in rows]
    common = dict(
        matched_records=subset,
        source_distmat="RF_TEST",
        full_distmat_names=full_names,
        translate_maps={"test.trees": translate},
        source_file_paths={"test.trees": str(trees_path)},
        source_preambles={"test.trees": preamble},
        is_rooted=True,
        summary_method="mrhipstr",
    )
    legacy_res = compute_consensus_tree_worker_entry(
        snapshots_path=str(sparse_path), **common
    )
    sdag_res = compute_consensus_tree_worker_entry(
        snapshots_path=str(facts_path), **common
    )
    legacy_facts_tree = _legacy_mrhipstr(
        facts, rows, canonical_translate=translate, nexus_preamble=preamble
    )

    assert sdag_res["snapshot_input_mode"] == "rooted_facts"
    assert sdag_res["mrhipstr_profile"]["input_mode"] == "rooted_facts"
    assert sdag_res["mrhipstr_profile"]["clade_collection_seconds"] == 0.0
    # Byte-exact parity with legacy MrHIPSTR on the same float32 RootedFactsSnapshot.
    assert sdag_res["nexus_bytes"] == legacy_facts_tree.nexus_bytes
    # Exact topology, counts, credibility, and statistics parity vs float64 source-Newick worker.
    assert sdag_res["cols_in_consensus_tree"] == legacy_res["cols_in_consensus_tree"]
    assert sdag_res["majority_clade_count"] == legacy_res["majority_clade_count"]
    assert sdag_res["negative_branch_count"] == legacy_res["negative_branch_count"]
    assert sdag_res["minimum_branch_length"] == pytest.approx(
        legacy_res["minimum_branch_length"], rel=1e-5, abs=1e-5
    )
    assert sdag_res["log_clade_credibility"] == pytest.approx(
        legacy_res["log_clade_credibility"], rel=1e-12, abs=1e-12
    )
    np.testing.assert_array_equal(sdag_res["counts"], legacy_res["counts"])
    for key, expected in legacy_res["mrhipstr_statistics"].items():
        if key == "topology_seconds":
            assert sdag_res["mrhipstr_statistics"][key] >= 0.0
        elif isinstance(expected, float):
            assert sdag_res["mrhipstr_statistics"][key] == pytest.approx(
                expected, rel=1e-12, abs=1e-12
            )
        else:
            assert sdag_res["mrhipstr_statistics"][key] == expected
