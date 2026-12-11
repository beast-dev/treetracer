"""Integration tests for sister-clade instability in the worker and Compare Consensus callbacks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

from treetracer import state
from treetracer.background_jobs import JobManager, JobState
from treetracer.callbacks import clade_explore
from treetracer.clade_freq._subprocess_worker import (
    compute_clade_frequencies_worker_entry,
)
from treetracer.rf import rf_distance_with_rooted_facts_from_newick_iter
from treetracer.rf.rooted_facts import rooted_facts_npz_payload
from treetracer.rf.sparse_snapshots import (
    SparseSnapshot,
    sparse_snapshot_npz_payload,
)


@pytest.fixture(autouse=True)
def _clean_analysis_results():
    state.clear_all_analysis_results()
    yield
    state.clear_all_analysis_results()


def _make_record(split_id, freq_1, freq_2, clade_size, *, in1=True, in2=True, instab=0.0, hover=""):
    mem = "both consensus trees" if (in1 and in2) else ("G1 only" if in1 else "G2 only")
    return {
        "split_id": split_id,
        "freq_1": freq_1,
        "freq_2": freq_2,
        "clade_size": clade_size,
        "in_consensus_tree_1": in1,
        "in_consensus_tree_2": in2,
        "consensus_tree_membership": mem,
        "clade_instability": instab,
        "instability_hover": hover,
    }


def _write_6taxon_rooted_npz(path):
    newicks = [
        "((((A:1,B:1):1,R:1):1,C:1):1,(D:1,E:1):1);",
        "((((A:1,B:1):1,R:1):1,C:1):1,(D:1,E:1):1);",
        "(((A:1,B:1):1,C:1):1,((D:1,E:1):1,R:1):1);",
        "(((A:1,B:1):1,C:1):1,(D:1,(E:1,R:1):1):1);",
    ]
    names = [f"tree-{i}" for i in range(len(newicks))]
    _, _, facts = rf_distance_with_rooted_facts_from_newick_iter(
        names, iter(newicks), [{}], [0] * len(newicks)
    )
    np.savez(path, **rooted_facts_npz_payload(facts))
    return facts


def test_worker_rooted_vs_unrooted(tmp_path):
    """Rooted facts returns has_instability=True + sorted tip_rows; generic CSR degrades cleanly."""
    rooted_path = tmp_path / "rooted.npz"
    facts = _write_6taxon_rooted_npz(rooted_path)
    all_cols = list(range(facts.n_clades))

    rooted = compute_clade_frequencies_worker_entry(
        snapshots_path=str(rooted_path), columns=all_cols,
        counts_1=None, counts_2=None, n_trees_1=0, n_trees_2=0,
        tree_names_1=["tree-0", "tree-1"], tree_names_2=["tree-2", "tree-3"],
        full_distmat_names=list(facts.tree_names),
        row_indices_1=[0, 1], row_indices_2=[2, 3],
    )
    assert rooted["has_instability"] is True
    assert len(rooted["tip_rows"]) == 6
    assert rooted["tip_rows"][0]["taxon"] == "R"
    assert rooted["tip_rows"][0]["d_sis"] == pytest.approx(0.875, abs=1e-12)
    assert all(row["clade_instability"] is not None for row in rooted["rows"])

    # Omitting row_indices preserves backward compatibility and disables instability cleanly.
    no_rows = compute_clade_frequencies_worker_entry(
        snapshots_path=str(rooted_path), columns=all_cols,
        counts_1=[1] * len(all_cols), counts_2=[1] * len(all_cols),
        n_trees_1=2, n_trees_2=2,
    )
    assert no_rows["has_instability"] is False and no_rows["tip_rows"] == []
    assert all(row["clade_instability"] is None for row in no_rows["rows"])

    # Generic unrooted CSR snapshot degrades cleanly to has_instability=False.
    csr_path = tmp_path / "unrooted.npz"
    sparse = SparseSnapshot(
        tree_names=("t0", "t1"), leaf_names=("A", "B", "C", "D"), n_clades=2,
        packed_clades=np.packbits(np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8), axis=1, bitorder="little"),
        row_offsets=np.array([0, 2, 4], dtype=np.uint64),
        column_indices=np.array([0, 1, 0, 1], dtype=np.uint32),
        rooted=False,
    )
    np.savez(csr_path, **sparse_snapshot_npz_payload(sparse))
    unrooted = compute_clade_frequencies_worker_entry(
        snapshots_path=str(csr_path), columns=[0, 1],
        counts_1=[1, 1], counts_2=[1, 1], n_trees_1=1, n_trees_2=1,
        row_indices_1=[0], row_indices_2=[1],
    )
    assert unrooted["has_instability"] is False and unrooted["tip_rows"] == []
    assert all(row["clade_instability"] is None for row in unrooted["rows"])


def test_finalizer_excludes_singletons_and_caches_instability(monkeypatch):
    """Finalizer drops clade_size==1 from scatter records and caches tip_rows server-side."""
    manager = JobManager(id_factory=lambda: "instab-job", clock=lambda: 10.0)
    monkeypatch.setattr(clade_explore, "job_manager", manager)
    monkeypatch.setattr(clade_explore, "add_log", lambda *_a, **_k: None)

    context = clade_explore._CladeComparisonFinalizationContext(
        source_distmat="RF_001", uid_1="uid-1", uid_2="uid-2", label_1="G1", label_2="G2",
        consensus_columns_1=frozenset({0, 1, 2}), consensus_columns_2=frozenset({0, 1, 3}),
        min_clade_size=2, exclusive_only=False,
    )
    worker_result = {
        "rows": [
            {"split_key": (0,), "column_j": 0, "freq_1": 1.0, "freq_2": 1.0, "clade_size": 1, "clade_instability": 0.5625, "instab_1": 0.0, "instab_2": 0.25, "d_sis": 0.875},
            {"split_key": (0, 1), "column_j": 1, "freq_1": 1.0, "freq_2": 1.0, "clade_size": 2, "clade_instability": 0.5, "instab_1": 0.0, "instab_2": 0.0, "d_sis": 1.0},
            {"split_key": (0, 1, 2), "column_j": 2, "freq_1": 1.0, "freq_2": 0.0, "clade_size": 3, "clade_instability": 0.0, "instab_1": 0.0, "instab_2": None, "d_sis": None},
        ],
        "leaf_names": ["A", "B", "C"],
        "has_instability": True,
        "tip_rows": [{
            "taxon_index": 0, "taxon": "A", "column_j": 0, "d_sis": 0.875,
            "instab_1": 0.0, "instab_2": 0.25, "combined_instability": 0.5625,
            "n_sisters_1": 1, "n_sisters_2": 2, "n_sisters_comb": 3,
            "p_cherry_1": 0.0, "p_cherry_2": 0.5,
            "top_sister_1": "{B, C} 100%", "top_sister_2": "B (cherry) 50%, C (cherry) 50%",
        }],
        "snapshot_input_mode": "rooted_facts",
        "elapsed": 0.01,
    }

    with ThreadPoolExecutor(max_workers=1) as executor:
        ref = manager.submit(
            executor, "clade_compare", lambda: worker_result,
            finalizer=partial(clade_explore._finalize_clade_comparison_job, context=context),
        )
        while manager.snapshot(ref).terminal is None:
            pass
        terminal = manager.snapshot(ref)

    assert terminal.state is JobState.SUCCEEDED
    assert "tip_rows" not in terminal.terminal.payload

    cached = state.get_clade_frequency_result(ref.job_id)
    assert cached["has_instability"] is True and len(cached["tip_rows"]) == 1
    assert (cached["label_1"], cached["label_2"]) == ("G1", "G2")
    # Singleton column 0 was excluded globally; unused per-group fields stay out of browser records.
    assert [r["clade_size"] for r in cached["records"]] == [2, 3]
    assert isinstance(cached["resolution"][0]["tip_names"], frozenset)
    assert cached["records"][0]["clade_instability"] == pytest.approx(0.5)
    assert set(cached["records"][0]).isdisjoint({"instab_1", "instab_2", "d_sis", "r2_sis", "n_eff_comb", "n_eff_1", "n_eff_2"})
    assert cached["records"][0]["instability_hover"] == (
        "<br>Clade Instab: 0.50 (N<sub>eff</sub>: 2.00; G1 1.00, G2 1.00)<br>D<sub>sis</sub>: 1"
    )
    assert cached["records"][1]["instability_hover"] == "<br>Clade Instab: 0.00 (N<sub>eff</sub>: 1.00)"
    assert clade_explore._format_instability_hover(0.75, 0.0023456, 0.74, 0.76) == (
        "<br>Clade Instab: 0.75 (N<sub>eff</sub>: 4.00; G1 3.85, G2 4.17)<br>D<sub>sis</sub>: 0.002346"
    )
    assert clade_explore._format_instability_hover(0.75, 1e-16, 0.75, 0.75) == (
        "<br>Clade Instab: 0.75 (N<sub>eff</sub>: 4.00; G1 4.00, G2 4.00)<br>D<sub>sis</sub>: 0"
    )
    assert (clade_explore._format_neff(1.0), clade_explore._format_neff(12.34), clade_explore._format_neff(124.4)) == ("1.00", "12.3", "124")
    assert cached["figure"]["data"][0]["marker"]["colorbar"]["title"] == {"text": "Clade size"}


def _registered_callback(name):
    from dash import _callback

    def matches():
        found = []
        for cb in _callback.GLOBAL_CALLBACK_MAP.values():
            fn = cb.get("callback")
            if fn is None:
                continue
            orig = getattr(fn, "__wrapped__", fn)
            if orig.__name__ == name:
                found.append(orig)
        return found

    found = matches()
    if not found:
        clade_explore.register_clade_explore_callbacks()
        found = matches()
    assert found, f"callback {name!r} not registered"
    return found[-1]


def _patch_ops(patch_obj):
    return {
        tuple(op["location"]): op["params"]["value"]
        for op in patch_obj.to_plotly_json()["operations"]
    }


def test_filter_patch_color_and_slider(monkeypatch):
    """Switching Color-by toggles sliders, patches cmin=0/cmax=1, lifts size-5 floor, and survives retheme."""
    toggle = _registered_callback("toggle_clade_freq_slider_wrappers")
    assert toggle("clade_size") == ({}, {"display": "none"})
    assert toggle("clade_instability") == ({"display": "none"}, {})

    records = [
        _make_record(0, 1.0, 1.0, 2, instab=0.5625, hover="<br>Sister instability: 0.563 (D<sub>sis</sub>: 0.875)"),
        _make_record(1, 0.9, 0.1, 12, in2=False, instab=0.05, hover="<br>Sister instability: 0.050"),
    ]

    filter_cb = _registered_callback("filter_clade_freq_plot")
    # Clade size mode with [5, 50] hides the size-2 jumping cherry.
    patch_size, banner_style, banner_text = filter_cb("clade_size", [5, 50], [0.0, 1.0], False, None, records, None)
    assert banner_style == {"display": "none"}
    assert banner_text == ""
    ops_size = _patch_ops(patch_size)
    assert ops_size[("data", 0, "x")] == [0.9]
    assert ops_size[("data", 0, "marker", "color")] == [12]
    assert ops_size[("data", 0, "marker", "cauto")] is True
    assert ops_size[("data", 0, "marker", "cmin")] is None
    assert ops_size[("data", 0, "marker", "colorbar", "title", "text")] == "Clade size"

    # Clade size upper bound isolates cherries ([2, 2]) and hides the size-12 clade.
    patch_size_hi, _, _ = filter_cb("clade_size", [2, 2], [0.0, 1.0], False, None, records, None)
    ops_size_hi = _patch_ops(patch_size_hi)
    assert ops_size_hi[("data", 0, "x")] == [1.0]
    assert ops_size_hi[("data", 0, "marker", "color")] == [2]

    # Clade instability mode lifts the size-5 floor, applies [lo, hi], and fixes colorbar to [0.0, 1.0].
    patch_instab, banner_style_i, _ = filter_cb("clade_instability", [5, 50], [0.25, 1.0], False, None, records, None)
    assert banner_style_i == {"display": "none"}
    ops_instab = _patch_ops(patch_instab)
    assert ops_instab[("data", 0, "x")] == [1.0]
    assert ops_instab[("data", 0, "marker", "color")] == [0.5625]
    assert ops_instab[("data", 0, "marker", "cauto")] is False
    assert ops_instab[("data", 0, "marker", "cmin")] == 0.0
    assert ops_instab[("data", 0, "marker", "cmax")] == 1.0
    assert ops_instab[("data", 0, "marker", "colorbar", "title", "text")] == "Instability"

    # Instability upper bound ([0.0, 0.25]) keeps only the low-instability clade.
    patch_instab_hi, _, _ = filter_cb("clade_instability", [5, 50], [0.0, 0.25], False, None, records, None)
    ops_instab_hi = _patch_ops(patch_instab_hi)
    assert ops_instab_hi[("data", 0, "x")] == [0.9]
    assert ops_instab_hi[("data", 0, "marker", "color")] == [0.05]

    # Theme toggle (Viridis -> Turbo) preserves cauto=False, cmin=0.0, cmax=1.0 and uirevision.
    import pandas as pd

    fig = clade_explore._build_scatter_fig(pd.DataFrame(records), "G1", "G2")
    assert fig.layout.uirevision == "clade-freq-scatter"
    fig.data[0].marker.cauto = False
    fig.data[0].marker.cmin = 0.0
    fig.data[0].marker.cmax = 1.0
    monkeypatch.setattr(clade_explore, "get_template", lambda: clade_explore.DARK_TEMPLATE)
    retheme_cb = _registered_callback("retheme_clade_scatter")
    rethemed = retheme_cb(clade_explore.DARK_TEMPLATE, fig.to_dict())
    assert rethemed.data[0].marker.cauto is False
    assert rethemed.data[0].marker.cmin == 0.0
    assert rethemed.data[0].marker.cmax == 1.0


def test_range_sliders_layout_and_dynamic_size_bounds():
    """Both scatter filters are RangeSliders with minRange=0 and clade-size ceiling syncs to data."""
    import dash_mantine_components as dmc
    from dash import no_update
    from treetracer.ui.panels.clade_freq import _add_clade_freq_panel

    def _walk(node):
        if node is None or isinstance(node, (str, int, float, bool)):
            return
        yield node
        children = getattr(node, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                yield from _walk(child)
        elif children is not None:
            yield from _walk(children)

    panel = _add_clade_freq_panel()
    by_id = {getattr(c, "id", None): c for c in _walk(panel) if getattr(c, "id", None)}
    size_slider = by_id["clade-freq-min-clade-size"]
    instab_slider = by_id["clade-freq-min-instability"]
    assert isinstance(size_slider, dmc.RangeSlider)
    assert size_slider.min == 2
    assert size_slider.max == 50
    assert size_slider.minRange == 0
    assert list(size_slider.value) == [2, 50]
    assert isinstance(instab_slider, dmc.RangeSlider)
    assert instab_slider.min == 0.0
    assert instab_slider.max == 1.0
    assert instab_slider.minRange == 0.0
    assert list(instab_slider.value) == [0.0, 1.0]
    clade_toggle = by_id["tanglegram-clade-toggle"]
    assert isinstance(clade_toggle, dmc.Switch)
    assert clade_toggle.label == "Connect clade"
    assert clade_toggle.color == "blue"
    assert clade_toggle.checked is False
    for btn_id in ("export-clade-scatter-button", "export-clade-tanglegram-button"):
        btn = by_id[btn_id]
        assert isinstance(btn, dmc.Button)
        assert btn.children == "Export"
        assert btn.disabled is True

    scatter_exp = _registered_callback("toggle_clade_scatter_export_button")
    tangle_exp = _registered_callback("toggle_clade_tanglegram_export_button")
    assert scatter_exp(None) is True
    assert tangle_exp(None) is True and tangle_exp(["u1", "u2"]) is False

    sync_bounds = _registered_callback("sync_clade_size_slider_bounds")

    # Larger tree (max clade size 120): expands ceiling and lifts top handle parked at old max.
    state.store_clade_frequency_result(
        "k-big",
        {"records": [{"clade_size": 2}, {"clade_size": 120}]},
    )
    assert scatter_exp("k-big") is False
    new_max, marks, new_val = sync_bounds("k-big", [5, 50], 50)
    assert new_max == 120
    assert marks[0]["value"] == 2 and marks[-1]["value"] == 120
    assert new_val == [5, 120]

    # Explicit user upper cap (< old_max) is preserved across same-size comparisons.
    out_max, _, out_val = sync_bounds("k-big", [5, 20], 120)
    assert out_max is no_update
    assert out_val is no_update

    # Switching to a tiny 3-tip tree (data_max == 2) resets lo to 2 and keeps max >= 3.
    state.store_clade_frequency_result("k-tiny", {"records": [{"clade_size": 2}]})
    tiny_max, tiny_marks, tiny_val = sync_bounds("k-tiny", [5, 120], 120)
    assert tiny_max == 3
    assert [m["value"] for m in tiny_marks] == [2, 3]
    assert tiny_val == [2, 3]

    # Missing/empty records returns no_update cleanly.
    assert sync_bounds(None, [5, 50], 50) == (no_update, no_update, no_update)


def _make_tip_rows(n, *, max_dsis=0.8):
    rows = []
    for i in range(n):
        d_sis = max_dsis if i == 0 else (0.2 if i == 1 and max_dsis > 0 else 0.0)
        comb = 0.75 if i == 2 else (0.5 if d_sis > 0 else 0.0)
        rows.append(
            {
                "taxon_index": i,
                "taxon": f"TAXON_{i:03d}",
                "column_j": i,
                "d_sis": d_sis,
                "instab_1": 0.75 if i == 2 else 0.0,
                "instab_2": 0.75 if i == 2 else 0.25 * (d_sis > 0),
                "combined_instability": comb,
                "n_sisters_1": 1,
                "n_sisters_2": 2,
                "n_sisters_comb": 3,
                "p_cherry_1": 0.0,
                "p_cherry_2": 0.5,
                "top_sister_1": "{A, B} 100%",
                "top_sister_2": "C (cherry) 50%, {D, E} 50%",
            }
        )
    return rows


def test_sync_controls_auto_sort_and_unrooted_fallback():
    """Reactive sync enables/disables instability, resets to clade_size, and auto-sorts when D_sis==0."""
    sync_cb = _registered_callback("sync_instability_controls_on_result")

    state.store_clade_frequency_result(
        "k-rooted",
        {"has_instability": True, "tip_rows": _make_tip_rows(5, max_dsis=0.8), "label_1": "G1", "label_2": "G2"},
    )
    opts, val, tip_off, sort_by, search, limit, tip_flt, exp_dis, ctrl_style = sync_cb(
        "k-rooted", "clade_instability"
    )
    assert opts[1]["disabled"] is False
    assert val == "clade_size"
    assert tip_off is True
    assert sort_by == "d_sis"
    assert search == ""
    assert limit == 50
    assert tip_flt is None
    assert exp_dis is False
    assert ctrl_style == {}

    # Identical selections (max D_sis == 0) auto-switch default sort to combined_instability.
    state.store_clade_frequency_result(
        "k-same",
        {"has_instability": True, "tip_rows": _make_tip_rows(5, max_dsis=0.0), "label_1": "G1", "label_2": "G1"},
    )
    _, _, _, sort_same, _, _, _, _, _ = sync_cb("k-same", "clade_size")
    assert sort_same == "combined_instability"

    # Unrooted snapshot disables instability option, turns on tooltip, and hides table controls.
    state.store_clade_frequency_result(
        "k-unrooted",
        {"has_instability": False, "tip_rows": [], "label_1": "U1", "label_2": "U2"},
    )
    opts_u, val_u, tip_off_u, _, _, _, tip_flt_u, exp_dis_u, ctrl_u = sync_cb(
        "k-unrooted", "clade_instability"
    )
    assert opts_u[1]["disabled"] is True
    assert val_u == "clade_size"
    assert tip_off_u is False
    assert tip_flt_u is None
    assert exp_dis_u is True
    assert ctrl_u == {"display": "none"}


def test_tip_table_search_sort_pagination_unrooted_and_tsv(monkeypatch, tmp_path):
    """Tip Table paginates at 50, searches across all L tips, sorts, renders unrooted fallback, and exports TSV."""
    from dash import no_update
    render_cb = _registered_callback("render_tip_instability_table")
    bump_cb = _registered_callback("bump_tip_instability_limit")
    export_cb = _registered_callback("export_tip_instability_tsv")

    tip_rows = _make_tip_rows(60, max_dsis=0.9)
    state.store_clade_frequency_result(
        "k-60",
        {"has_instability": True, "tip_rows": tip_rows, "label_1": "Run 1", "label_2": "Run 2"},
    )

    table, badge, badge_style, summary, more_style, _footer = render_cb(
        "k-60", "", "d_sis", 50, None
    )
    assert badge == "2 D_sis > 0.05"
    assert badge_style == {}
    assert "Showing 50 of 60 tips" in summary
    assert "2 with D_sis > 0.05" in summary
    assert "3 with N_comb > 1.5" in summary
    assert more_style == {}
    # Two-row grouped header: N_eff spans G1 / G2 / Comb, alongside Taxon, D_sis, Group %.
    group_cells, sub_cells = table.children[1].children[0].children, table.children[1].children[1].children
    assert group_cells[0].children == "Taxon"
    assert (group_cells[1].children.children[0], group_cells[1].children.children[1].children, group_cells[1].colSpan) == ("N", "eff", 3)
    assert (group_cells[2].children.title, group_cells[2].children.children[0], group_cells[2].children.children[1].children) == ("Net Sister Dissimilarity Coefficient (0–1)", "D", "sis")
    assert (group_cells[3].children.children, group_cells[3].children.title) == ("Group %", "% of total instability explained by differences between the two groups.")
    assert [c.children.children for c in sub_cells] == ["G1", "G2", "Comb"]
    assert all("1 / (1 -" not in c.children.title for c in sub_cells)

    tbody_rows = table.children[2].children
    assert len(tbody_rows) == 50
    for idx, (taxon, g1, g2, comb, dsis, r2, r2_cls) in enumerate((
        ("TAXON_000", "1.00", "1.33", "2.00", "0.90", "78%", "tt-tip-col-r2"),
        ("TAXON_001", "1.00", "1.33", "2.00", "0.20", "44%", "tt-tip-col-r2"),
        ("TAXON_002", "4.00", "4.00", "4.00", "0.00", "0%", "tt-tip-col-r2 tt-r2-muted"),
        ("TAXON_003", "1.00", "1.00", "1.00", "0.00", "—", "tt-tip-col-r2 tt-r2-muted"),
    )):
        cells = tbody_rows[idx].children
        assert cells[0].children.children == taxon
        assert [cells[1].children, cells[2].children, cells[3].children] == [g1, g2, comb]
        assert cells[4].children.children == dsis
        assert (cells[5].children, cells[5].className) == (r2, r2_cls)

    # Pagination bump -> 100 hides Show more.
    assert bump_cb(1, 50) == 100
    table_all, _, _, summary_all, more_all, _ = render_cb("k-60", "", "d_sis", 100, None)
    assert len(table_all.children[2].children) == 60
    assert "Showing 60 of 60 tips" in summary_all
    assert more_all == {"display": "none"}

    # Search finds taxon #59 beyond initial 50-row cap.
    table_q, _, _, _, _, _ = render_cb("k-60", "059", "d_sis", 50, None)
    assert len(table_q.children[2].children) == 1
    assert table_q.children[2].children[0].children[0].children.children == "TAXON_059"

    # Sort by combined_instability puts TAXON_002 (Comb.=0.75) first; active tip filter highlights TAXON_000.
    table_comb, _, _, _, _, footer_sel = render_cb(
        "k-60", "", "combined_instability", 50, {"taxon": "TAXON_000", "result_key": "k-60"}
    )
    assert table_comb.children[2].children[0].children[0].children.children == "TAXON_002"
    selected_rows = [tr for tr in table_comb.children[2].children if tr.className == "tt-tip-row-selected"]
    assert len(selected_rows) == 1
    assert "TAXON_000" in str(footer_sel)
    assert "(2.00 eff.)" in str(footer_sel)

    # TSV export opens native save dialog and writes header + all 60 tips.
    seen_default = []
    out_file = tmp_path / "out.tsv"

    def _fake_save(default_filename="output.tsv", **_kwargs):
        seen_default.append(default_filename)
        return str(out_file)

    monkeypatch.setattr(clade_explore, "_save_file_dialog", _fake_save)
    notif = export_cb(1, "k-60")
    assert seen_default == ["Run_1_vs_Run_2_tip_instability.tsv"]
    assert len(out_file.read_text(encoding="utf-8").strip().splitlines()) == 61
    assert notif.color == "green"

    # OS-illegal characters (e.g. Windows ':', '\', '*', '?') in renamed labels are sanitized.
    state.store_clade_frequency_result(
        "k-win",
        {
            "has_instability": True,
            "tip_rows": tip_rows[:2],
            "label_1": "Run 1: early/late",
            "label_2": 'G2\\*?"<>|',
        },
    )
    export_cb(2, "k-win")
    assert seen_default[-1] == "Run_1_early_late_vs_G2_tip_instability.tsv"

    # Cancelled dialog returns no_update.
    monkeypatch.setattr(clade_explore, "_save_file_dialog", lambda **_kwargs: None)
    assert export_cb(2, "k-60") is no_update

    # Borderline threshold check at N_comb > 1.5: I=0.25 (N_comb=1.33) is stable, I=0.34 (N_comb~=1.515) is unstable.
    mild = dict(_make_tip_rows(1, max_dsis=0.0)[0], taxon="MILD", combined_instability=0.25)
    above = dict(_make_tip_rows(1, max_dsis=0.0)[0], taxon="ABOVE", combined_instability=0.34)
    state.store_clade_frequency_result(
        "k-border",
        {"has_instability": True, "tip_rows": [mild, above], "label_1": "G1", "label_2": "G2"},
    )
    _, border_badge, _, border_summary, _, _ = render_cb("k-border", "", "d_sis", 50, None)
    assert border_badge == "1 unstable"
    assert "1 with N_comb > 1.5" in border_summary

    # Unrooted empty-state card.
    state.store_clade_frequency_result(
        "k-unr",
        {"has_instability": False, "tip_rows": [], "label_1": "U1", "label_2": "U2"},
    )
    empty_body, _, empty_badge_style, _, _, _ = render_cb("k-unr", "", "d_sis", 50, None)
    assert "Tip Instability Unavailable" in str(empty_body)
    assert empty_badge_style == {"display": "none"}


def test_tip_click_filters_scatter_banner_and_dismiss():
    """Tip filter stacks with scatter controls and clade dot clicks without resetting data[0]."""
    from dash import no_update

    store_click = _registered_callback("store_scatter_click")
    dismiss_cb = _registered_callback("dismiss_tip_selection_banner")
    filter_cb = _registered_callback("filter_clade_freq_plot")
    marker_cb = _registered_callback("update_click_marker")

    # Scatter click stamps kind="clade" and clears clickData; banner dismiss clears click store only in tip mode.
    clade_payload, cleared_click = store_click(
        {"points": [{"x": 1.0, "y": 0.0, "customdata": [0, 3, "G1 only", ""]}]},
        "k-rings",
        None,
        None,
    )
    assert cleared_click is None
    assert clade_payload["kind"] == "clade"
    assert clade_payload["split_id"] == 0
    assert dismiss_cb(1, {"kind": "tip", "taxon": "R", "result_key": "k-rings"}) == (None, None)
    assert dismiss_cb(1, clade_payload) == (no_update, None)

    records = [
        _make_record(0, 1.0, 0.0, 3, in2=False),
        _make_record(1, 0.0, 0.5, 2, in1=False),
        _make_record(2, 1.0, 1.0, 2, instab=0.5),
    ]
    state.store_clade_frequency_result(
        "k-rings",
        {
            "records": records,
            "resolution": {
                0: {"source_distmat": "RF_001", "column_j": 10, "tip_names": ("A", "B", "R")},
                1: {"source_distmat": "RF_001", "column_j": 11, "tip_names": ("E", "R")},
                2: {"source_distmat": "RF_001", "column_j": 12, "tip_names": ("A", "B")},
            },
            "pair": ("u1", "u2"),
            "has_instability": True,
            "tip_rows": [],
        },
    )
    tip_filter = {"taxon": "R", "result_key": "k-rings"}

    # Active tip filter R in clade_instability mode filters data[0] to splits 0 and 1.
    patch_tip, banner_style, banner_text = filter_cb(
        "clade_instability", [3, 50], [0.0, 1.0], False, tip_filter, records, {"kind": "tip", "taxon": "R"}
    )
    ops = _patch_ops(patch_tip)
    assert ops[("data", 0, "x")] == [1.0, 0.0]
    assert ops[("data", 0, "y")] == [0.0, 0.5]
    assert ops[("data", 1, "x")] == []
    assert banner_style == {}
    assert banner_text == "Showing 2 clades containing R"

    # Changing scatter controls (Clade size in [3, 50]) stacks with tip filter R AND keeps visible clade ring.
    patch_tip_sz, banner_sz_style, banner_sz = filter_cb(
        "clade_size", [3, 50], [0.0, 1.0], False, tip_filter, records, clade_payload
    )
    ops_tip_sz = _patch_ops(patch_tip_sz)
    assert ops_tip_sz[("data", 0, "x")] == [1.0]
    assert ops_tip_sz[("data", 1, "x")] == [1.0]
    assert ops_tip_sz[("data", 1, "y")] == [0.0]
    assert banner_sz_style == {}
    assert banner_sz == "Showing 1 clade containing R"

    # Filtering out the currently ringed clade (Clade size in [4, 50]) clears the ring cleanly.
    patch_filtered_out, _, _ = filter_cb(
        "clade_size", [4, 50], [0.0, 1.0], False, tip_filter, records, clade_payload
    )
    assert _patch_ops(patch_filtered_out)[("data", 1, "x")] == []

    # Clicking a clade dot inside the subselection only patches data[1] (never touches data[0]).
    patch_clade = marker_cb(clade_payload, records)
    clade_ops = _patch_ops(patch_clade)
    assert ("data", 0, "x") not in clade_ops
    assert clade_ops[("data", 1, "x")] == [1.0]
    assert clade_ops[("data", 1, "y")] == [0.0]

    # Clicking a tip clears the single-clade ring on data[1] without touching data[0].
    patch_tip_ring = marker_cb({"kind": "tip", "taxon": "R", "result_key": "k-rings"}, records)
    tip_ring_ops = _patch_ops(patch_tip_ring)
    assert ("data", 0, "x") not in tip_ring_ops
    assert tip_ring_ops[("data", 1, "x")] == []
    assert marker_cb(None, None) is no_update

    # Dismissing the tip filter (tip_filter=None) restores all clades in data[0], hides banner,
    # and keeps the ring if a clade is currently focused.
    patch_clear, clear_style, clear_text = filter_cb(
        "clade_size", [2, 50], [0.0, 1.0], False, None, records, clade_payload
    )
    clear_ops = _patch_ops(patch_clear)
    assert clear_ops[("data", 0, "x")] == [1.0, 0.0, 1.0]
    assert clear_ops[("data", 1, "x")] == [1.0]
    assert clear_style == {"display": "none"}
    assert clear_text == ""


def test_click_selected_clade_toggles_off():
    """Re-clicking the selected red circle clears selection or restores the active tip view."""
    from dash import no_update

    store_click = _registered_callback("store_scatter_click")
    marker_cb = _registered_callback("update_click_marker")
    click_evt = {"points": [{"x": 1.0, "y": 0.0, "customdata": [0, 3, "G1 only", ""]}]}
    other_evt = {"points": [{"x": 0.0, "y": 0.5, "customdata": [1, 2, "G2 only", ""]}]}
    tip_filter = {"taxon": "R", "result_key": "k-tog"}

    # First click selects clade 0 and resets clickData to None so Dash fires on re-click.
    selected, reset_1 = store_click(click_evt, "k-tog", None, None)
    assert selected["kind"] == "clade" and selected["split_id"] == 0
    assert reset_1 is None
    assert store_click(None, "k-tog", selected, None) == (no_update, no_update)

    # Clicking clade 0 again with no tip filter clears to None and resets clickData.
    undone, reset_2 = store_click(click_evt, "k-tog", selected, None)
    assert undone is None and reset_2 is None
    assert _patch_ops(marker_cb(undone, [{"split_id": 0}]))[("data", 1, "x")] == []

    # Clicking a different dot switches directly to clade 1.
    sel_other, reset_3 = store_click(other_evt, "k-tog", selected, tip_filter)
    assert sel_other["kind"] == "clade" and sel_other["split_id"] == 1
    assert reset_3 is None

    # Clicking the selected clade 1 again WITH an active tip filter returns to tip view.
    back_to_tip, reset_4 = store_click(other_evt, "k-tog", sel_other, tip_filter)
    assert back_to_tip["kind"] == "tip"
    assert back_to_tip["taxon"] == "R"
    assert back_to_tip["result_key"] == "k-tog"
    assert reset_4 is None
    assert _patch_ops(marker_cb(back_to_tip, [{"split_id": 1}]))[("data", 1, "x")] == []


def test_select_tip_instability_row_click_toggle_and_layout_guard(monkeypatch):
    """Pattern-matching tip click selects/toggles off and ignores layout re-renders with value=None."""
    from types import SimpleNamespace
    from dash import no_update

    select_cb = _registered_callback("select_tip_instability_row")

    # Layout re-render (e.g. Show more / sort / search): another row still has n_clicks=1,
    # while the triggered newly mounted button has value=None -> must no-op.
    monkeypatch.setattr(
        clade_explore,
        "ctx",
        SimpleNamespace(
            triggered=[{"prop_id": '{"taxon":"TAXON_050","type":"tip-instability-focus"}.n_clicks', "value": None}],
            triggered_id={"type": "tip-instability-focus", "taxon": "TAXON_050"},
        ),
    )
    assert select_cb([1, None], "k-sel", {"taxon": "TAXON_000", "result_key": "k-sel"}) == (
        no_update,
        no_update,
    )

    # Real click on TAXON_000 selects it in both click-store and filter-store.
    monkeypatch.setattr(
        clade_explore,
        "ctx",
        SimpleNamespace(
            triggered=[{"prop_id": '{"taxon":"TAXON_000","type":"tip-instability-focus"}.n_clicks', "value": 1}],
            triggered_id={"type": "tip-instability-focus", "taxon": "TAXON_000"},
        ),
    )
    click_payload, filter_payload = select_cb([1, None], "k-sel", None)
    assert click_payload["kind"] == "tip"
    assert click_payload["taxon"] == "TAXON_000"
    assert click_payload["result_key"] == "k-sel"
    assert filter_payload == {"taxon": "TAXON_000", "result_key": "k-sel"}

    # Re-clicking the same active taxon toggles both stores off.
    assert select_cb([2, None], "k-sel", filter_payload) == (None, None)

    # Stale tip_filter from an older result_key does not toggle off a fresh click.
    stale_click, stale_filter = select_cb(
        [1, None], "k-new", {"taxon": "TAXON_000", "result_key": "k-old"}
    )
    assert stale_click["taxon"] == "TAXON_000"
    assert stale_click["result_key"] == "k-new"
    assert stale_filter == {"taxon": "TAXON_000", "result_key": "k-new"}


def test_tip_mode_tanglegram_consensus_sisters_complement_and_clear():
    """Tip tanglegram highlights G1/G2 sisters; toggles connect sisters and clear overlays cleanly."""
    from dash import no_update

    nexus = lambda nwk: f"#NEXUS\nBegin trees;\ntree t1 = [&R] {nwk}\nEnd;\n".encode("utf-8")
    ce = clade_explore
    state.clear_all_consensus_trees()
    ce.clear_clade_freq_caches()
    try:
        uid1 = state.cache_consensus_tree(nexus("((((A:1,B:1):1,R:1):1,C:1):1,(D:1,E:1):1);"))
        uid2 = state.cache_consensus_tree(nexus("(((A:1,B:1):1,C:1):1,(D:1,(E:1,R:1):1):1);"))
        for uid, name in ((uid1, "G1"), (uid2, "G2")):
            state.register_consensus_tree(
                source_distmat="RF_001", mode="Between", run=None, uuid=uid,
                consensus_tree={"tree_name": name}, selection=[],
                log_clade_credibility=0.0, cols_in_consensus_tree=[10],
            )
        state.store_clade_frequency_result(
            "k-tang",
            {
                "records": [],
                "resolution": {
                    0: {"source_distmat": "RF_001", "column_j": 10, "tip_names": frozenset(("A", "B"))},
                    1: {"source_distmat": "RF_001", "column_j": 11, "tip_names": frozenset(("A", "B", "R"))},
                },
                "pair": (uid1, uid2),
                "has_instability": True,
                "tip_rows": [{
                    "taxon": "R", "d_sis": 0.875,
                    "top_sister_1": "2-tip sister (100%)",
                    "top_sister_2": "1-tip cherry (50%), 2-tip sister (50%)",
                }],
            },
        )

        draw_cb = _registered_callback("draw_tanglegram")
        comp_cb = _registered_callback("toggle_complement_highlights")
        sister_cb = _registered_callback("toggle_sister_connectors")
        clade_conn_cb = _registered_callback("toggle_clade_connectors")

        tip_click = {"kind": "tip", "taxon": "R", "result_key": "k-tang", "_t": 1}
        # Tip mode with Connect sisters OFF: origin sister branches/MRCA diamonds, no backbone or sister tip markers, clade-only toggles disabled.
        fig, pair, title, comp_disabled, clade_disabled = draw_cb(tip_click, uid1, uid2, 1, None, False, False, False)
        assert pair == [uid1, uid2] and comp_disabled is True and clade_disabled is True and len(fig.data) == ce._TANGLEGRAM_N_TRACES == 19
        assert all(t.type == "scattergl" for t in fig.data)
        assert fig.data[0].mode == "lines" and fig.data[1].mode == "lines"
        rethemed = _registered_callback("retheme_clade_tanglegram")("plotly_dark", fig.to_dict())
        assert all(t.type == "scattergl" for t in rethemed.data)
        assert ce._tanglegram_height(1, 100_000) == ce._TANGLEGRAM_DEFAULT_MAX_HEIGHT
        assert ce._tanglegram_height(2, 100_000) == ce._TANGLEGRAM_WEBGL_MAX_HEIGHT
        assert ce._tanglegram_height(3, 200) == 660
        assert (
            ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED
            < ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT
            < ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT
            < ce._TANGLEGRAM_CONNECTORS
        )
        assert fig.data[ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED].line.width == 1.0
        assert fig.data[ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT].line.width == 1.0
        assert fig.data[ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT].line.width == 1.0
        assert fig.data[ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED].marker.color == ce._TIP_SISTER_ACCENT_SHARED
        assert (
            len(fig.data[ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED].x)
            == len(fig.data[ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT].x)
            == len(fig.data[ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT].x)
            == 0
        )
        assert list(fig.data[ce._TANGLEGRAM_HIGHLIGHT_LEFT].text) == list(fig.data[ce._TANGLEGRAM_HIGHLIGHT_RIGHT].text) == ["R"]
        assert len(fig.data[ce._TANGLEGRAM_CONNECTORS].x) == 3
        assert len(fig.data[ce._TANGLEGRAM_MRCA_SUBTREE].x) == 6
        assert fig.data[ce._TANGLEGRAM_MRCA_SUBTREE].line.color == ce._ROGUE_TIP_ACCENT
        assert len(fig.data[ce._TANGLEGRAM_SISTER_BRANCH_LEFT].x) > 0 and len(fig.data[ce._TANGLEGRAM_SISTER_BRANCH_RIGHT].x) > 0
        assert fig.data[ce._TANGLEGRAM_SISTER_BRANCH_LEFT].line.color == ce._TIP_SISTER_ACCENT_LEFT
        assert fig.data[ce._TANGLEGRAM_SISTER_BRANCH_LEFT].line.color != ce._MRCA_ACCENT
        assert fig.data[ce._TANGLEGRAM_SISTER_BRANCH_RIGHT].line.color == ce._TIP_SISTER_ACCENT
        assert all(x <= 1.0 for x in fig.data[ce._TANGLEGRAM_SISTER_BRANCH_LEFT].x if x is not None)
        assert all(x >= 1.6 for x in fig.data[ce._TANGLEGRAM_SISTER_BRANCH_RIGHT].x if x is not None)
        assert len(fig.data[ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED].x) == 0
        assert len(fig.data[ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT].x) == 0
        assert len(fig.data[ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT].x) == 0
        assert list(fig.data[ce._TANGLEGRAM_SISTER_MRCA_LEFT].text) == ["G1 sister MRCA — 2 tips"]
        assert list(fig.data[ce._TANGLEGRAM_SISTER_MRCA_RIGHT].text) == ["G2 sister MRCA — 1 tip"]
        assert "0.88" in str(title)

        # Clade-only toggles no-op in tip mode, and all toggles no-op on mismatched/unrendered pairs.
        assert comp_cb(True, tip_click, uid1, uid2, [uid1, uid2]) is no_update
        assert clade_conn_cb(True, tip_click, uid1, uid2, [uid1, uid2]) is no_update
        assert sister_cb(True, tip_click, uid1, uid2, None) is no_update
        assert sister_cb(True, tip_click, uid1, uid2, [uid1, "other-uid"]) is no_update

        # Connect sisters ON in tip mode for R: disjoint G1 sister (A, B) & G2 sister (E) -> empty shared bucket; branches & MRCA stay on origin side only.
        on_ops = _patch_ops(sister_cb(True, tip_click, uid1, uid2, [uid1, uid2]))
        assert on_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED, "x")] == []
        assert on_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED, "x")] == []
        assert len(on_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")]) == 6
        assert len(on_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT, "x")]) == 3
        assert len(on_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "x")]) == 4
        assert len(on_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT, "x")]) == 2
        assert len(on_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_LEFT, "x")]) == len(fig.data[ce._TANGLEGRAM_SISTER_BRANCH_LEFT].x)
        assert len(on_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_RIGHT, "x")]) == len(fig.data[ce._TANGLEGRAM_SISTER_BRANCH_RIGHT].x)
        assert all(x <= 1.0 for x in on_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_LEFT, "x")] if x is not None)
        assert all(x >= 1.6 for x in on_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_RIGHT, "x")] if x is not None)
        assert on_ops[("data", ce._TANGLEGRAM_SISTER_MRCA_LEFT, "text")] == ["G1 sister MRCA — 2 tips"]
        assert on_ops[("data", ce._TANGLEGRAM_SISTER_MRCA_RIGHT, "text")] == ["G2 sister MRCA — 1 tip"]

        # Overlapping sisters partition into strictly disjoint shared (amber) / G1-only (purple) / G2-only (green) buckets:
        # Tip C: G1 sister {A, B, R}, G2 sister {A, B} -> shared={A, B}, G1-only={R}, G2-only={}.
        c_ops = _patch_ops(sister_cb(True, {"kind": "tip", "taxon": "C", "result_key": "k-tang", "_t": 10}, uid1, uid2, [uid1, uid2]))
        assert set(c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED, "text")]) == {"A", "B"}
        assert len(c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED, "x")]) == 4
        assert len(c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED, "x")]) == 6
        assert c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "text")] == ["R", "R"]
        assert len(c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")]) == 3
        assert c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT, "x")] == []
        assert c_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT, "x")] == []
        # Tip D: G1 sister {E}, G2 sister {E, R} -> shared={E}, G1-only={}, G2-only={R}.
        d_ops = _patch_ops(sister_cb(True, {"kind": "tip", "taxon": "D", "result_key": "k-tang", "_t": 11}, uid1, uid2, [uid1, uid2]))
        assert d_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED, "text")] == ["E", "E"]
        assert len(d_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED, "x")]) == 3
        assert d_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "x")] == []
        assert d_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")] == []
        assert d_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT, "text")] == ["R", "R"]
        assert len(d_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT, "x")]) == 3
        # Tip A: identical sister {B} in both trees -> drawn once in shared amber, empty G1/G2-only traces.
        a_ops = _patch_ops(sister_cb(True, {"kind": "tip", "taxon": "A", "result_key": "k-tang", "_t": 12}, uid1, uid2, [uid1, uid2]))
        assert a_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED, "text")] == ["B", "B"]
        assert len(a_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED, "x")]) == 3
        assert a_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "x")] == a_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT, "x")] == []
        assert a_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")] == a_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT, "x")] == []

        # Connect sisters OFF in tip mode hides connectors and sister tip markers while keeping origin branches/MRCA.
        off_ops = _patch_ops(sister_cb(False, tip_click, uid1, uid2, [uid1, uid2]))
        assert (
            off_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED, "x")]
            == off_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")]
            == off_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT, "x")]
            == []
        )
        assert off_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED, "x")] == []
        assert off_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "x")] == []
        assert off_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT, "x")] == []
        assert off_ops[("data", ce._TANGLEGRAM_SISTER_MRCA_LEFT, "text")] == ["G1 sister MRCA — 2 tips"]

        # Clade mode ({A, B}, monophyletic in BOTH trees): default Connect clade OFF shows blue subtrees without red tips or connectors.
        clade_both = {"kind": "clade", "split_id": 0, "result_key": "k-tang", "_t": 2}
        assert comp_cb(False, clade_both, uid1, uid2, [uid1, "other-uid"]) is no_update
        assert clade_conn_cb(True, clade_both, uid1, uid2, [uid1, "other-uid"]) is no_update
        patch_clade, pair2, _, comp_disabled_clade, clade_disabled_clade = draw_cb(
            clade_both, uid1, uid2, 1, [uid1, uid2], False, False, False
        )
        assert pair2 is no_update and comp_disabled_clade is False and clade_disabled_clade is False
        clade_ops = _patch_ops(patch_clade)
        assert all(clade_ops[("data", idx, "x")] == [] for idx in ce._TANGLEGRAM_SISTER_INDICES)
        assert len(clade_ops[("data", ce._TANGLEGRAM_MRCA_SUBTREE, "x")]) > 0
        assert clade_ops[("data", ce._TANGLEGRAM_MRCA_SUBTREE, "line", "color")] == ce._MRCA_ACCENT
        assert clade_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "x")] == []
        assert clade_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_RIGHT, "x")] == []
        assert clade_ops[("data", ce._TANGLEGRAM_CONNECTORS, "x")] == []

        # Connect clade ON/OFF toggles blue tip circles and translucent blue connectors in place and persists across clade clicks.
        cc_on_ops = _patch_ops(clade_conn_cb(True, clade_both, uid1, uid2, [uid1, uid2]))
        assert len(cc_on_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "x")]) == 2
        assert len(cc_on_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_RIGHT, "x")]) == 2
        assert len(cc_on_ops[("data", ce._TANGLEGRAM_CONNECTORS, "x")]) == 6
        assert cc_on_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "marker", "color")] == ce._MRCA_MARKER
        assert cc_on_ops[("data", ce._TANGLEGRAM_CONNECTORS, "line", "color")] == ce._MRCA_CONN
        cc_off_ops = _patch_ops(clade_conn_cb(False, clade_both, uid1, uid2, [uid1, uid2]))
        assert cc_off_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "x")] == []
        assert cc_off_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_RIGHT, "x")] == []
        assert cc_off_ops[("data", ce._TANGLEGRAM_CONNECTORS, "x")] == []
        patch_clade_on, _, _, _, _ = draw_cb(clade_both, uid1, uid2, 1, [uid1, uid2], False, False, True)
        clade_on_ops = _patch_ops(patch_clade_on)
        assert len(clade_on_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "x")]) == 2
        assert len(clade_on_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_RIGHT, "x")]) == 2
        assert len(clade_on_ops[("data", ce._TANGLEGRAM_CONNECTORS, "x")]) == 6
        assert clade_on_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "marker", "color")] == ce._MRCA_MARKER
        assert clade_on_ops[("data", ce._TANGLEGRAM_CONNECTORS, "line", "color")] == ce._MRCA_CONN
        # Switching back to rogue-tip mode on the same pair restores red branch/tip/connector colours.
        patch_tip_again, _, _, _, _ = draw_cb(tip_click, uid1, uid2, 1, [uid1, uid2], False, False, True)
        tip_again_ops = _patch_ops(patch_tip_again)
        assert len(tip_again_ops[("data", ce._TANGLEGRAM_MRCA_SUBTREE, "x")]) == 6
        assert tip_again_ops[("data", ce._TANGLEGRAM_MRCA_SUBTREE, "line", "color")] == ce._ROGUE_TIP_ACCENT
        assert tip_again_ops[("data", ce._TANGLEGRAM_HIGHLIGHT_LEFT, "marker", "color")] == ce._ROGUE_TIP_ACCENT
        assert tip_again_ops[("data", ce._TANGLEGRAM_CONNECTORS, "line", "color")] == ce._ROGUE_TIP_CONN

        # Connect sisters ON for {A, B}: colors G1 sister (R, left only) & G2 sister (C, right only) branches + origin MRCAs + connectors.
        cs_ops = _patch_ops(sister_cb(True, clade_both, uid1, uid2, [uid1, uid2]))
        assert cs_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "text")] == ["R", "R"]
        assert cs_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT, "text")] == ["C", "C"]
        assert len(cs_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_LEFT, "x")]) > 0 and len(cs_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_RIGHT, "x")]) > 0
        assert all(x <= 1.0 for x in cs_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_LEFT, "x")] if x is not None)
        assert all(x >= 1.6 for x in cs_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_RIGHT, "x")] if x is not None)
        assert cs_ops[("data", ce._TANGLEGRAM_SISTER_MRCA_LEFT, "text")] == ["G1 sister MRCA — 1 tip"]
        assert cs_ops[("data", ce._TANGLEGRAM_SISTER_MRCA_RIGHT, "text")] == ["G2 sister MRCA — 1 tip"]
        assert len(cs_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")]) == len(cs_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT, "x")]) == 3

        # Clade mode ({A, B, R}, monophyletic ONLY in G1, broken in G2): only purple G1 sister (C) drawn.
        clade_g1_only = {"kind": "clade", "split_id": 1, "result_key": "k-tang", "_t": 3}
        g1_ops = _patch_ops(sister_cb(True, clade_g1_only, uid1, uid2, [uid1, uid2]))
        assert g1_ops[("data", ce._TANGLEGRAM_TIP_SISTER_TIPS_LEFT, "text")] == ["C", "C"]
        assert len(g1_ops[("data", ce._TANGLEGRAM_SISTER_BRANCH_LEFT, "x")]) > 0
        assert len(g1_ops[("data", ce._TANGLEGRAM_SISTER_MRCA_LEFT, "x")]) == 1
        assert len(g1_ops[("data", ce._TANGLEGRAM_TIP_SISTER_CONN_LEFT, "x")]) == 3
        for idx in (
            ce._TANGLEGRAM_SISTER_BRANCH_RIGHT,
            ce._TANGLEGRAM_SISTER_MRCA_RIGHT,
            ce._TANGLEGRAM_TIP_SISTER_TIPS_SHARED,
            ce._TANGLEGRAM_TIP_SISTER_CONN_SHARED,
            ce._TANGLEGRAM_TIP_SISTER_TIPS_RIGHT,
            ce._TANGLEGRAM_TIP_SISTER_CONN_RIGHT,
        ):
            assert g1_ops[("data", idx, "x")] == []

        # Complement toggle ON/OFF on broken clade {A, B, R} uses complement-only helper cleanly.
        comp_on_ops = _patch_ops(comp_cb(True, clade_g1_only, uid1, uid2, [uid1, uid2]))
        assert len(comp_on_ops[("data", ce._TANGLEGRAM_COMPLEMENT_TIPS, "x")]) > 0
        assert comp_on_ops[("data", ce._TANGLEGRAM_COMPLEMENT_TIPS, "marker", "color")] == ce._COMPLEMENT_ACCENT
        assert comp_on_ops[("data", ce._TANGLEGRAM_COMPLEMENT_CONN, "line", "color")] == ce._COMPLEMENT_CONN
        assert ce._COMPLEMENT_ACCENT != ce._TIP_SISTER_ACCENT
        comp_off_ops = _patch_ops(comp_cb(False, clade_g1_only, uid1, uid2, [uid1, uid2]))
        assert comp_off_ops[("data", ce._TANGLEGRAM_COMPLEMENT_TIPS, "x")] == []
        assert comp_off_ops[("data", ce._TANGLEGRAM_COMPLEMENT_CONN, "x")] == []

        # Dismissing selection (click_data=None) Patches all dynamic overlays back to [].
        patch_clear, pair3, title_clear, comp_disabled_clear, clade_disabled_clear = draw_cb(
            None, uid1, uid2, 1, [uid1, uid2], False, True, True
        )
        assert pair3 is no_update and title_clear == "" and comp_disabled_clear is False and clade_disabled_clear is False
        clear_ops = _patch_ops(patch_clear)
        assert all(clear_ops[("data", idx, "x")] == [] for idx in ce._TANGLEGRAM_DYNAMIC_INDICES)
    finally:
        state.clear_all_consensus_trees()
        ce.clear_clade_freq_caches()

