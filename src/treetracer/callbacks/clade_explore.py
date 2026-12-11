"""Clade Exploration tab — consensus-tree clade-frequency comparison.

Split out of ``callbacks/diagnostics.py``: the clade-frequency scatter
+ tanglegram is exploratory phylogenetics, not a convergence
diagnostic, so it lives in its own tab and its own module. This module
owns the tab's RF-matrix selector, the per-matrix consensus tree table, the
two-consensus-tree Compare workflow, and the scatter / tanglegram rendering.
"""

import functools
import json
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from dash import (
    dcc, html, callback, clientside_callback,
    Input, Output, State, no_update, Patch, ALL, ctx,
)
import dash_mantine_components as dmc
import plotly.graph_objects as go
import numpy as np
import pandas as pd

from .. import state
from ..background_jobs import JobBusyError, JobRef, JobState, job_manager
from ..clade_freq.layout import parse_nexus, build_tree_traces, _collect_nodes
from ..clade_freq.sister_instability import (
    format_tip_instability_tsv,
    resolve_n_eff,
    resolve_r2_sis,
)
from ..icons import icon
from ..logger import add_log, notif_id
from ..theme import get_template, DARK_TEMPLATE
from ..plot_utils import retheme_figure
from ..ui.widgets import computing_banner
from . import persistent_worker
from ._helpers import _save_file_dialog
from .compute import _get_executor
from .job_reconcile import (
    is_compute_busy,
    terminal_delivery_marker,
    terminal_event_for_job,
)


# ---------------------------------------------------------------------------
# Tanglegram caches
# ---------------------------------------------------------------------------
# Re-parsing the consensus tree NEXUS bytes on every scatter click was the dominant
# cost of ``draw_tanglegram`` for big trees (~280 taxa = 100s of ms per
# click). These two caches plus a deterministic trace layout in the
# tanglegram figure let the callback Patch only the dynamic traces
# (highlight markers + connectors) when the consensus tree pair hasn't changed.


@functools.lru_cache(maxsize=64)
def _get_parsed_consensus_tree(uid):
    """Parse the cached NEXUS for a consensus tree uuid into a laid-out Node tree.

    Cached so repeat clicks on a tanglegram don't re-parse the same
    NEXUS file. Keyed on uuid — when a consensus tree is dropped from the LRU
    cache its uuid is recycled, but since the cached_consensus_tree key
    space is random-tokens, false hits are impossibly rare.
    """
    nexus = state.get_cached_consensus_tree(uid)
    if nexus is None:
        return None
    root, _translate = parse_nexus(nexus)
    return root


def _compute_yspans(root):
    """Map ``id(node)`` -> ``(y_lo, y_hi)``, the y-range of a node's
    descendant tips.

    The layout ranks tips by an in-order traversal, so every subtree's
    tips form one unbroken y-band. That turns an MRCA lookup into an
    O(depth) top-down descent — see ``_find_mrca``.
    """
    spans = {}

    def walk(node):
        if not node.children:
            spans[id(node)] = (node.y, node.y)
            return node.y, node.y
        lo = hi = None
        for child in node.children:
            clo, chi = walk(child)
            lo = clo if lo is None else min(lo, clo)
            hi = chi if hi is None else max(hi, chi)
        spans[id(node)] = (lo, hi)
        return lo, hi

    walk(root)
    return spans


def _find_mrca(root, spans, ymin, ymax):
    """Deepest node whose descendant-tip y-band covers ``[ymin, ymax]``
    — the MRCA of the tip set with that y-extent. Siblings have
    disjoint bands, so at most one child can cover the range; when none
    does, the set straddles this node's children and the node itself is
    the MRCA."""
    node = root
    while node.children:
        nxt = None
        for child in node.children:
            lo, hi = spans[id(child)]
            if lo <= ymin and hi >= ymax:
                nxt = child
                break
        if nxt is None:
            break
        node = nxt
    return node


def _plot_x(x, x_offset, x_scale, x_flip):
    scaled = x * x_scale
    return (x_offset - scaled) if x_flip else (x_offset + scaled)


def _subtree_branch_segments(mrca, x_offset, x_scale, x_flip):
    """L-shaped branch segments (in plot coords) for the subtree rooted at ``mrca``."""
    xs, ys = [], []
    for node in _collect_nodes(mrca):
        nx = _plot_x(node.x, x_offset, x_scale, x_flip)
        for child in node.children:
            xs += [nx, _plot_x(child.x, x_offset, x_scale, x_flip), None]
            ys += [child.y, child.y, None]
        if node.children:
            child_ys = [c.y for c in node.children]
            xs += [nx, nx, None]
            ys += [min(child_ys), max(child_ys), None]
    return xs, ys


def _compute_node_sisters(root):
    """Map node id (and tip name) -> ``(parent, siblings)`` for O(1) sister lookup."""
    sisters = {}
    for node in _collect_nodes(root):
        for child in node.children:
            entry = (node, [sib for sib in node.children if sib is not child])
            sisters[id(child)] = entry
            if child.is_tip:
                sisters[child.name] = entry
    return sisters


def _sister_branch_segments(parent, siblings, x_offset, x_scale, x_flip):
    """Rectangular branch segments for a node's immediate sister subtree(s)."""
    xs, ys = [], []
    px = _plot_x(parent.x, x_offset, x_scale, x_flip)
    for sib in siblings:
        # Stem edge back to parent ensures single-tip (cherry) sisters draw visibly.
        xs += [px, _plot_x(sib.x, x_offset, x_scale, x_flip), None]
        ys += [sib.y, sib.y, None]
        if sib.children:
            sub_x, sub_y = _subtree_branch_segments(sib, x_offset, x_scale, x_flip)
            xs += sub_x
            ys += sub_y
    return xs, ys


def _branch_overlay_trace(xs, ys, color):
    return dict(
        type="scattergl",
        x=xs,
        y=ys,
        mode="lines",
        line=dict(color=color, width=2),
        hoverinfo="skip",
        showlegend=False,
    )


@functools.lru_cache(maxsize=32)
def _get_tanglegram_layout(uid1, uid2):
    """Pre-computed layout values that don't depend on which clade is
    highlighted — scales, tip plot-coordinates, plot height.

    Returned dict keys:
        root1, root2    laid-out Node roots (from the parsed cache)
        scale1, scale2  per-tree x scale so both trees fit in [0, 1]
        right_start     x_offset of the right tree (gap + 1.0)
        tips1, tips2    dict[name, (plot_x, plot_y)] for fast highlight
                        lookups; plot_x is post-scale, post-flip
        max_y           tallest tip y across both trees, drives height
        skeleton_traces 2 static branch traces (left, right); dimmed
                        with no backbone tip markers
        yspan1, yspan2  id(node) -> (y_lo, y_hi) per tree, for O(depth)
                        MRCA descent
    """
    root1 = _get_parsed_consensus_tree(uid1)
    root2 = _get_parsed_consensus_tree(uid2)
    if root1 is None or root2 is None:
        return None

    nodes1 = _collect_nodes(root1)
    nodes2 = _collect_nodes(root2)
    max_x1 = max(n.x for n in nodes1) or 1.0
    max_x2 = max(n.x for n in nodes2) or 1.0
    scale1 = 1.0 / max_x1
    scale2 = 1.0 / max_x2

    # GAP is the empty middle band where the red tip-connector lines
    # live. Bigger feels less cramped on dense (~280 tip) trees and
    # gives the eye room to follow each line.
    GAP = 0.6
    right_start = 1.0 + GAP

    # Skeleton: branches only (no grey backbone tip markers); tip markers
    # appear only via overlay traces when the relevant toggle is active.
    left_skeleton = build_tree_traces(
        root1, x_offset=0.0, x_scale=scale1, x_flip=False,
        highlight=set(), show_tips=False,
    )
    right_skeleton = build_tree_traces(
        root2, x_offset=right_start + 1.0, x_scale=scale2, x_flip=True,
        highlight=set(), show_tips=False,
    )

    tips1 = {
        n.name: (_plot_x(n.x, 0.0, scale1, False), n.y)
        for n in nodes1 if n.is_tip
    }
    tips2 = {
        n.name: (_plot_x(n.x, right_start + 1.0, scale2, True), n.y)
        for n in nodes2 if n.is_tip
    }
    max_y = max(
        max((n.y for n in nodes1 if n.is_tip), default=0),
        max((n.y for n in nodes2 if n.is_tip), default=0),
    )

    # Dim the branch skeleton (0 = left, 1 = right) so coloured overlays pop.
    skeleton = [left_skeleton[0], right_skeleton[0]]
    skeleton[0]["line"]["color"] = _SKELETON_DIM
    skeleton[1]["line"]["color"] = _SKELETON_DIM

    return {
        "root1": root1,
        "root2": root2,
        "scale1": scale1,
        "scale2": scale2,
        "right_start": right_start,
        "tips1": tips1,
        "tips2": tips2,
        "max_y": max_y,
        "skeleton_traces": skeleton,
        "yspan1": _compute_yspans(root1),
        "yspan2": _compute_yspans(root2),
        "sisters1": _compute_node_sisters(root1),
        "sisters2": _compute_node_sisters(root2),
    }


# Trace indices in the assembled tanglegram figure (branches and sister
# connectors come before the red tip/connector overlays so the selected tip
# always draws cleanly on top). Skeleton indices (0, 1) are static branches only.
#
#   0: left branches             (static, dimmed)
#   1: right branches            (static, dimmed)
#   2: focus branches            (dynamic) — blue clade MRCA subtree / red rogue-tip stem
#   3: G1 sister branches        (dynamic) — purple, left (G1) tree only
#   4: G2 sister branches        (dynamic) — green, right (G2) tree only
#   5: shared sister connectors  (dynamic) — amber low-alpha, Connect sisters ON
#   6: G1-only sister connectors (dynamic) — purple, Connect sisters ON
#   7: G2-only sister connectors (dynamic) — green, Connect sisters ON
#   8: shared sister tips        (dynamic) — amber, Connect sisters ON
#   9: G1-only sister tips       (dynamic) — purple, Connect sisters ON
#  10: G2-only sister tips       (dynamic) — green, Connect sisters ON
#  11: left highlight tips       (dynamic) — blue (clade) / red (selected tip)
#  12: right highlight tips      (dynamic) — blue (clade) / red (selected tip)
#  13: highlight connectors      (dynamic) — blue (clade) / red (selected tip)
#  14: clade MRCA markers        (dynamic) — clade mode only
#  15: G1 sister MRCA marker     (dynamic) — purple diamond, left (G1) tree only
#  16: G2 sister MRCA marker     (dynamic) — green diamond, right (G2) tree only
#  17: complement tips           (dynamic) — teal, Clade complement ON
#  18: complement connectors     (dynamic) — teal, Clade complement ON
_TANGLEGRAM_MRCA_SUBTREE            = 2
_TANGLEGRAM_SISTER_BRANCH_LEFT      = 3
_TANGLEGRAM_SISTER_BRANCH_RIGHT     = 4
_TANGLEGRAM_TIP_SISTER_CONN_SHARED  = 5
_TANGLEGRAM_TIP_SISTER_CONN_LEFT    = 6
_TANGLEGRAM_TIP_SISTER_CONN_RIGHT   = 7
_TANGLEGRAM_TIP_SISTER_TIPS_SHARED  = 8
_TANGLEGRAM_TIP_SISTER_TIPS_LEFT    = 9
_TANGLEGRAM_TIP_SISTER_TIPS_RIGHT   = 10
_TANGLEGRAM_HIGHLIGHT_LEFT          = 11
_TANGLEGRAM_HIGHLIGHT_RIGHT         = 12
_TANGLEGRAM_CONNECTORS              = 13
_TANGLEGRAM_MRCA_MARKER             = 14
_TANGLEGRAM_SISTER_MRCA_LEFT        = 15
_TANGLEGRAM_SISTER_MRCA_RIGHT       = 16
_TANGLEGRAM_COMPLEMENT_TIPS         = 17
_TANGLEGRAM_COMPLEMENT_CONN         = 18
_TANGLEGRAM_N_TRACES                = 19
_TANGLEGRAM_BRANCH_INDICES = frozenset((
    _TANGLEGRAM_MRCA_SUBTREE,
    _TANGLEGRAM_SISTER_BRANCH_LEFT,
    _TANGLEGRAM_SISTER_BRANCH_RIGHT,
))
_TANGLEGRAM_SISTER_INDICES = (
    _TANGLEGRAM_SISTER_BRANCH_LEFT,
    _TANGLEGRAM_SISTER_BRANCH_RIGHT,
    _TANGLEGRAM_TIP_SISTER_CONN_SHARED,
    _TANGLEGRAM_TIP_SISTER_CONN_LEFT,
    _TANGLEGRAM_TIP_SISTER_CONN_RIGHT,
    _TANGLEGRAM_TIP_SISTER_TIPS_SHARED,
    _TANGLEGRAM_TIP_SISTER_TIPS_LEFT,
    _TANGLEGRAM_TIP_SISTER_TIPS_RIGHT,
    _TANGLEGRAM_SISTER_MRCA_LEFT,
    _TANGLEGRAM_SISTER_MRCA_RIGHT,
)
_TANGLEGRAM_DYNAMIC_INDICES = (
    _TANGLEGRAM_MRCA_SUBTREE,
    *_TANGLEGRAM_SISTER_INDICES,
    _TANGLEGRAM_HIGHLIGHT_LEFT,
    _TANGLEGRAM_HIGHLIGHT_RIGHT,
    _TANGLEGRAM_CONNECTORS,
    _TANGLEGRAM_MRCA_MARKER,
    _TANGLEGRAM_COMPLEMENT_TIPS,
    _TANGLEGRAM_COMPLEMENT_CONN,
)

# Colours for the MRCA and tip-sister emphasis overlays (Mantine / Open Color).
_SKELETON_DIM             = "#c8c8c8"   # branches outside the highlighted subtree
_MRCA_ACCENT              = "#1c7ed6"   # blue (blue.7): selected clade MRCA subtree
_MRCA_CONN                = "rgba(28,126,214,0.35)"
_ROGUE_TIP_ACCENT         = "#e63946"   # red: selected unstable taxon branch & tips
_ROGUE_TIP_CONN           = "rgba(230,57,70,0.7)"
_TIP_SISTER_ACCENT_SHARED = "#f08c00"   # amber (yellow.8): taxa shared by both sisters
_TIP_SISTER_ACCENT_LEFT   = "#ae3ec9"   # purple (grape.7): G1 consensus sister
_TIP_SISTER_ACCENT        = "#2f9e44"   # green (green.8): G2 consensus sister
_TIP_SISTER_CONN_SHARED   = "rgba(240,140,0,0.30)"
_TIP_SISTER_CONN_LEFT     = "rgba(174,62,201,0.45)"
_TIP_SISTER_CONN_RIGHT    = "rgba(47,158,68,0.45)"
_MRCA_MARKER              = "#1864ab"   # blue diamond & clade tip markers
_TIP_SISTER_MARKER_LEFT   = "#862e9c"   # purple diamond marker
_TIP_SISTER_MARKER_RIGHT  = "#2b8a3e"   # green diamond marker
_COMPLEMENT_ACCENT        = "#0ca678"   # teal (teal.7): MRCA complement tips
_COMPLEMENT_CONN          = "rgba(12,166,120,0.7)"

# Off-white backbone for dark mode: the light-grey ``_SKELETON_DIM``
# recedes on a white canvas, but needs to be lighter to stay legible
# against the dark plotly_dark canvas.
_SKELETON_DIM_DARK = "#cfcfcf"


def _is_dark():
    """True when the dark Plotly template is active (theme toggle)."""
    return get_template() == DARK_TEMPLATE


def _backbone_color():
    """Skeleton (backbone) branch colour for the current theme."""
    return _SKELETON_DIM_DARK if _is_dark() else _SKELETON_DIM


def _scatter_colorscale():
    """Clade-size colour scale. Viridis' dark low-end sinks into the dark
    canvas, so dark mode uses the higher-contrast Turbo."""
    return "Turbo" if _is_dark() else "Viridis"


def _highlight_overlay_trace(
    tips_by_name,
    highlight,
    *,
    color="#e63946",
    size=8,
    extra="",
    also_tips=None,
):
    """Build a coloured tip-marker overlay trace (optionally across both trees)."""
    xs, ys, names = [], [], []
    tip_maps = (tips_by_name, also_tips) if also_tips is not None else (tips_by_name,)
    for name in highlight:
        for tip_map in tip_maps:
            coord = tip_map.get(name)
            if coord is None:
                continue
            xs.append(coord[0])
            ys.append(coord[1])
            names.append(name)
    return dict(
        type="scattergl",
        x=xs, y=ys,
        mode="markers",
        marker=dict(color=color, size=size),
        text=names,
        hovertemplate=f"%{{text}}<extra>{extra}</extra>",
        showlegend=False,
    )


def _connector_overlay_trace(
    tips1,
    tips2,
    highlight,
    *,
    color="rgba(230,57,70,0.7)",
    width=1.5,
    extra="",
):
    """Build a connector overlay between the two trees for tips present on both sides."""
    xs, ys, names = [], [], []
    for name in highlight:
        c1 = tips1.get(name)
        c2 = tips2.get(name)
        if c1 is None or c2 is None:
            continue
        xs += [c1[0], c2[0], None]
        ys += [c1[1], c2[1], None]
        names.append(name)
    return dict(
        type="scattergl",
        x=xs, y=ys,
        mode="lines",
        line=dict(color=color, width=width),
        text=[n for n in names for _ in range(3)],
        hovertemplate=f"%{{text}}<extra>{extra}</extra>",
        showlegend=False,
    )


def _patch_traces(traces_by_idx: dict[int, dict | None]) -> Patch:
    """Build a Dash Patch updating x/y/text and marker/line colour by trace index."""
    patch = Patch()
    for idx, trace in traces_by_idx.items():
        patch["data"][idx]["x"] = trace["x"] if trace else []
        patch["data"][idx]["y"] = trace["y"] if trace else []
        if idx not in _TANGLEGRAM_BRANCH_INDICES:
            patch["data"][idx]["text"] = trace["text"] if trace else []
        if trace:
            if "marker" in trace and "color" in trace["marker"]:
                patch["data"][idx]["marker"]["color"] = trace["marker"]["color"]
            if "line" in trace and "color" in trace["line"]:
                patch["data"][idx]["line"]["color"] = trace["line"]["color"]
    return patch


def _mrca_diamond_trace(xs, ys, texts, color, *, size=9):
    # Scattergl (same WebGL canvas as branches/tips/connectors) so trace
    # insertion order keeps MRCA diamonds painted on top; Plotly's WebGL
    # canvas sits above the SVG layer and would hide SVG diamonds.
    return dict(
        type="scattergl",
        x=xs,
        y=ys,
        mode="markers",
        marker=dict(
            symbol="diamond",
            size=size,
            color=color,
            line=dict(color="white", width=1.5),
        ),
        text=texts,
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    )


def _sister_side_geometry(
    sib_entry,
    sister_names,
    *,
    origin_tree,
    connect: bool,
    show_origin: bool,
    label: str,
):
    """Build origin-side branch segments and MRCA diamond for one sister clade."""
    bx, by, mx, my, mtext = [], [], [], [], []
    if not sib_entry or not sister_names or not (connect or show_origin):
        return bx, by, mx, my, mtext

    o_spans, o_xoff, o_xscale, o_xflip = origin_tree
    parent, siblings = sib_entry
    bx, by = _sister_branch_segments(parent, siblings, o_xoff, o_xscale, o_xflip)
    node = siblings[0] if len(siblings) == 1 else parent
    lo, hi = o_spans[id(node)]
    n = int(round(hi - lo)) + 1
    mx.append(_plot_x(node.x, o_xoff, o_xscale, o_xflip))
    my.append(node.y)
    mtext.append(f"{label} MRCA — {n} tip{'s' if n != 1 else ''}")
    return bx, by, mx, my, mtext


def _sister_overlay_bundle(
    s1,
    s2,
    layout,
    *,
    connect: bool,
    show_origin_when_disconnected: bool,
) -> dict[int, dict]:
    """Build all 10 sister traces keyed by tanglegram trace index.

    Branches and MRCA diamonds stay per-origin tree (G1 purple left, G2 green
    right), while tip markers and cross-tree connectors partition taxa into
    three disjoint sets — shared (amber), G1-only (purple), and G2-only
    (green) — so overlapping sisters never stack alpha lines or paint one
    side's markers over the other.
    """
    tips1, tips2 = layout["tips1"], layout["tips2"]
    right_xoff = layout["right_start"] + 1.0
    names1 = [n.name for sib in s1[1] for n in _collect_nodes(sib) if n.is_tip] if s1 else []
    names2 = [n.name for sib in s2[1] for n in _collect_nodes(sib) if n.is_tip] if s2 else []

    out: dict[int, dict] = {}
    for (
        sib_entry, names, label, accent, marker_color, origin_tree, branch_idx, mrca_idx,
    ) in (
        (
            s1, names1, "G1 sister", _TIP_SISTER_ACCENT_LEFT, _TIP_SISTER_MARKER_LEFT,
            (layout["yspan1"], 0.0, layout["scale1"], False),
            _TANGLEGRAM_SISTER_BRANCH_LEFT, _TANGLEGRAM_SISTER_MRCA_LEFT,
        ),
        (
            s2, names2, "G2 sister", _TIP_SISTER_ACCENT, _TIP_SISTER_MARKER_RIGHT,
            (layout["yspan2"], right_xoff, layout["scale2"], True),
            _TANGLEGRAM_SISTER_BRANCH_RIGHT, _TANGLEGRAM_SISTER_MRCA_RIGHT,
        ),
    ):
        bx, by, mx, my, mtext = _sister_side_geometry(
            sib_entry, names, origin_tree=origin_tree,
            connect=connect, show_origin=show_origin_when_disconnected, label=label,
        )
        out[branch_idx] = _branch_overlay_trace(bx, by, accent)
        out[mrca_idx] = _mrca_diamond_trace(mx, my, mtext, marker_color)

    set1, set2 = set(names1), set(names2)
    shared = [name for name in names1 if name in set2] if connect else []
    only1 = [name for name in names1 if name not in set2] if connect else []
    only2 = [name for name in names2 if name not in set1] if connect else []

    for bucket, label, accent, conn_color, o_tips, l_tips, conn_idx, tips_idx in (
        (
            shared, "Shared sister", _TIP_SISTER_ACCENT_SHARED, _TIP_SISTER_CONN_SHARED,
            tips1, tips2, _TANGLEGRAM_TIP_SISTER_CONN_SHARED, _TANGLEGRAM_TIP_SISTER_TIPS_SHARED,
        ),
        (
            only1, "G1 sister", _TIP_SISTER_ACCENT_LEFT, _TIP_SISTER_CONN_LEFT,
            tips1, tips2, _TANGLEGRAM_TIP_SISTER_CONN_LEFT, _TANGLEGRAM_TIP_SISTER_TIPS_LEFT,
        ),
        (
            only2, "G2 sister", _TIP_SISTER_ACCENT, _TIP_SISTER_CONN_RIGHT,
            tips2, tips1, _TANGLEGRAM_TIP_SISTER_CONN_RIGHT, _TANGLEGRAM_TIP_SISTER_TIPS_RIGHT,
        ),
    ):
        out[conn_idx] = _connector_overlay_trace(
            tips1, tips2, bucket, color=conn_color, width=1.0, extra=label,
        )
        out[tips_idx] = _highlight_overlay_trace(
            o_tips, bucket, color=accent, size=7, extra=label, also_tips=l_tips,
        )
    return out


def _tip_sister_overlay_traces(taxon, layout, *, connect: bool) -> dict[int, dict]:
    """Build all 10 sister overlay traces for a selected tip."""
    return _sister_overlay_bundle(
        layout["sisters1"].get(taxon) if taxon else None,
        layout["sisters2"].get(taxon) if taxon else None,
        layout, connect=connect, show_origin_when_disconnected=True,
    )


def _clade_sister_overlay_traces(highlight, layout, *, connect: bool) -> dict[int, dict]:
    """Build all 10 sister overlay traces for a selected clade on monophyletic sides only."""
    if not connect:
        return _sister_overlay_bundle(
            None, None, layout, connect=False, show_origin_when_disconnected=False
        )
    entries = []
    for root, spans, tips, sisters in (
        (layout["root1"], layout["yspan1"], layout["tips1"], layout["sisters1"]),
        (layout["root2"], layout["yspan2"], layout["tips2"], layout["sisters2"]),
    ):
        ys = [tips[name][1] for name in highlight if name in tips]
        if len(ys) != len(highlight) or not ys:
            entries.append(None)
            continue
        mrca = _find_mrca(root, spans, min(ys), max(ys))
        mrca_tips = {n.name for n in _collect_nodes(mrca) if n.is_tip}
        entries.append(sisters.get(id(mrca)) if mrca_tips == highlight else None)
    return _sister_overlay_bundle(
        entries[0], entries[1], layout, connect=True, show_origin_when_disconnected=False
    )


def _complement_overlay_traces(complement1, complement2, tips1, tips2) -> dict[int, dict]:
    """Build the teal marker + connector traces for complementary tips on both trees."""
    all_comp = complement1 | complement2
    return {
        _TANGLEGRAM_COMPLEMENT_TIPS: _highlight_overlay_trace(
            tips1, all_comp, color=_COMPLEMENT_ACCENT, size=8, also_tips=tips2
        ),
        _TANGLEGRAM_COMPLEMENT_CONN: _connector_overlay_trace(
            tips1, tips2, all_comp, color=_COMPLEMENT_CONN, width=1.5
        ),
    }


def _complement_tips_for_clade(highlight, layout) -> dict[str, set]:
    """Compute per-tree MRCA complement tip sets without building branch geometry."""
    complement = {"tips1": set(), "tips2": set()}
    for key, root, spans, tips in (
        ("tips1", layout["root1"], layout["yspan1"], layout["tips1"]),
        ("tips2", layout["root2"], layout["yspan2"], layout["tips2"]),
    ):
        ys = [tips[name][1] for name in highlight if name in tips]
        if ys:
            mrca = _find_mrca(root, spans, min(ys), max(ys))
            complement[key] = {n.name for n in _collect_nodes(mrca) if n.is_tip} - highlight
    return complement


def _build_tip_branch_trace(taxon, layout):
    """Build the red terminal stem branch for a single selected rogue taxon on both trees."""
    xs, ys = [], []
    for sisters, tips, x_offset, x_scale, x_flip in (
        (layout["sisters1"], layout["tips1"], 0.0, layout["scale1"], False),
        (layout["sisters2"], layout["tips2"], layout["right_start"] + 1.0, layout["scale2"], True),
    ):
        entry = sisters.get(taxon)
        coord = tips.get(taxon)
        if not entry or not coord:
            continue
        px = _plot_x(entry[0].x, x_offset, x_scale, x_flip)
        xs += [px, coord[0], None]
        ys += [coord[1], coord[1], None]
    return _branch_overlay_trace(xs, ys, _ROGUE_TIP_ACCENT)


def _build_mrca_traces(highlight, layout):
    """Build MRCA-emphasis subtree/marker overlay traces and per-tree complement sets."""
    sub_x, sub_y, marker_x, marker_y, marker_text = [], [], [], [], []
    complement_per_tree = {"tips1": set(), "tips2": set()}

    for key, root, spans, tips, x_offset, x_scale, x_flip in (
        ("tips1", layout["root1"], layout["yspan1"], layout["tips1"], 0.0, layout["scale1"], False),
        ("tips2", layout["root2"], layout["yspan2"], layout["tips2"], layout["right_start"] + 1.0, layout["scale2"], True),
    ):
        ys = [tips[name][1] for name in highlight if name in tips]
        if not ys:
            continue
        mrca = _find_mrca(root, spans, min(ys), max(ys))
        seg_x, seg_y = _subtree_branch_segments(mrca, x_offset, x_scale, x_flip)
        sub_x += seg_x
        sub_y += seg_y
        lo, hi = spans[id(mrca)]
        marker_x.append(_plot_x(mrca.x, x_offset, x_scale, x_flip))
        marker_y.append(mrca.y)
        marker_text.append(f"MRCA — {int(round(hi - lo)) + 1} tips")
        complement_per_tree[key] = {n.name for n in _collect_nodes(mrca) if n.is_tip} - highlight

    return (
        _branch_overlay_trace(sub_x, sub_y, _MRCA_ACCENT),
        _mrca_diamond_trace(marker_x, marker_y, marker_text, _MRCA_MARKER, size=10),
        complement_per_tree,
    )


def _tanglegram_title_children(label1, label2, highlight,
                               in_1=False, in_2=False):
    """Build the tanglegram's title as Dash children for the sticky
    ``clade-freq-tanglegram-title`` div above the graph.

    The title lives outside the figure so it doesn't scroll off the
    top of the viewport when the user expands the tree (the figure
    can grow to tens of thousands of pixels tall). Returns a list of
    ``html.Span`` elements — the consensus tree label whose tree contains the
    clade is drawn green, the other in default colour, and the
    middle segment shows the clade size.
    """
    green = "#2f9e44"
    def fmt(label, contains):
        style = {"fontWeight": "bold"}
        if contains:
            style["color"] = green
        return html.Span(label, style=style)
    return [
        fmt(label1, in_1),
        html.Span("  ←   "),
        html.Span(f"clade: {len(highlight)} tips"),
        html.Span("   →  "),
        fmt(label2, in_2),
    ]


def _g1_g2_sister_spans(sister_1: str, sister_2: str) -> list:
    """Color-coded compact G1 (purple) -> G2 (green) sister summary matching the tanglegram."""
    return [
        html.Span("● G1: ", style={"color": _TIP_SISTER_ACCENT_LEFT, "fontWeight": 600}),
        html.Span(sister_1),
        html.Span("  →  ", style={"fontWeight": 600, "color": "#e63946"}),
        html.Span("● G2: ", style={"color": _TIP_SISTER_ACCENT, "fontWeight": 600}),
        html.Span(sister_2),
    ]


def _tanglegram_tip_title_children(taxon, tip_row):
    """Sticky tanglegram title for a selected tip showing D_sis and color-coded G1 -> G2 sisters."""
    parts = [
        html.Span("Tip ", style={"fontWeight": 500}),
        dmc.Badge(
            taxon,
            color="red",
            variant="light",
            size="md",
            style={
                "fontFamily": "var(--mantine-font-family-monospace)",
                "textTransform": "none",
                "verticalAlign": "middle",
            },
        ),
    ]
    if tip_row is not None:
        parts.append(
            html.Span(
                [
                    html.Span(
                        ["   ", "D", html.Sub("sis"), f": {float(tip_row['d_sis']):.2f} · "],
                        title="Net Sister Dissimilarity Coefficient",
                    ),
                    *_g1_g2_sister_spans(
                        str(tip_row.get("top_sister_1", "—")),
                        str(tip_row.get("top_sister_2", "—")),
                    ),
                ],
                style={"fontSize": "14px", "fontWeight": 400},
            )
        )
    return parts


# Slider-default-aware tanglegram height. The slider value 1..5 is
# "pixels per tip" — fine for small trees, but at 1000+ taxa even
# px_per_tip=1 produces a ~1500 px figure that overflows the viewport
# on first render. Cap at ``_TANGLEGRAM_DEFAULT_MAX_HEIGHT`` while the
# user is at the default; when expanded, cap at ``_TANGLEGRAM_WEBGL_MAX_HEIGHT``
# so physical canvas height stays within browser WebGL framebuffer limits
# (16,384 px at 2x Retina DPR).
_TANGLEGRAM_DEFAULT_MAX_HEIGHT = 700  # px, fits typical browser viewports
_TANGLEGRAM_WEBGL_MAX_HEIGHT = 8000   # px, <= 16,000 physical px at 2x DPR


def _tanglegram_height(px_per_tip, max_y):
    px_per_tip = px_per_tip or 1
    natural = int(max_y * px_per_tip) + 60
    cap = _TANGLEGRAM_DEFAULT_MAX_HEIGHT if px_per_tip == 1 else _TANGLEGRAM_WEBGL_MAX_HEIGHT
    return max(300, min(natural, cap))


def _tanglegram_placeholder_fig():
    """The empty-state figure that lives in the tanglegram panel
    before any Compare+click has happened — also restored when the
    user clears all data."""
    return {
        "data": [],
        "layout": {
            "height": 200,
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "plot_bgcolor": "rgba(0,0,0,0)",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "margin": {"l": 0, "r": 0, "t": 0, "b": 0},
            "annotations": [{
                "text": "Select two consensus trees and click "
                        "<b>Compare Clade Frequencies</b>,"
                        " then click a dot in the scatter "
                        "above to draw the tanglegram.",
                "xref": "paper", "yref": "paper",
                "x": 0.5, "y": 0.5,
                "showarrow": False,
                "font": {"size": 13, "color": "#888"},
                "align": "center",
            }],
        },
    }


def clear_clade_freq_caches():
    """Drop every per-session cache used by the Clade Frequency
    Comparison feature.

    Called from ``sidebar.clear_uploads`` so a Clear-data click
    actually wipes the parsed-NEXUS and layout LRUs. Managed comparison
    payloads and their click-resolution maps live in ``state`` and are cleared
    by ``state.clear_all_analysis_results`` in the same reset transaction.
    """
    _get_parsed_consensus_tree.cache_clear()
    _get_tanglegram_layout.cache_clear()


def _format_dsis_sigfig(value: float) -> str:
    """Format D_sis to 4 significant figures, snapping floating-point dust to 0."""
    v = float(value)
    return "0" if abs(v) < 1e-12 else f"{v:.4g}"


def _format_neff(value: float) -> str:
    """Format effective disjoint sisters compactly for table cells and hover text."""
    v = max(1.0, float(value))
    return f"{v:.0f}" if v >= 100.0 else (f"{v:.1f}" if v >= 10.0 else f"{v:.2f}")


def _format_r2_pct(r2: float | None) -> str:
    """Format ANOVA R^2 share as an integer percentage, or em-dash when no instability exists."""
    return "—" if r2 is None else f"{round(100.0 * float(r2))}%"


def _format_instability_hover(
    clade_instab,
    d_sis,
    instab_1=None,
    instab_2=None,
    *,
    n_eff_comb=None,
    n_eff_1=None,
    n_eff_2=None,
) -> str:
    if clade_instab is None:
        return ""
    ne_comb = resolve_n_eff(n_eff_comb, clade_instab)
    ne_1 = resolve_n_eff(n_eff_1, instab_1)
    ne_2 = resolve_n_eff(n_eff_2, instab_2)
    groups = f"; G1 {_format_neff(ne_1)}, G2 {_format_neff(ne_2)}" if (ne_1 is not None and ne_2 is not None) else ""
    text = f"<br>Clade Instab: {float(clade_instab):.2f} (N<sub>eff</sub>: {_format_neff(ne_comb)}{groups})"
    return text + (f"<br>D<sub>sis</sub>: {_format_dsis_sigfig(d_sis)}" if d_sis is not None else "")


def _scatter_customdata(df_plot: pd.DataFrame) -> list[list[Any]]:
    if df_plot.empty:
        return []
    hover = (
        df_plot["instability_hover"]
        if "instability_hover" in df_plot.columns
        else [""] * len(df_plot)
    )
    return [
        [int(sid), int(size), str(mem), str(inst)]
        for sid, size, mem, inst in zip(
            df_plot["split_id"],
            df_plot["clade_size"],
            df_plot["consensus_tree_membership"],
            hover,
        )
    ]


def _build_scatter_fig(df_plot, label1, label2):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1,
        line=dict(color="grey", width=1, dash="dash"),
        layer="below",
    )
    # ``Scattergl`` (WebGL) instead of ``Scatter`` (SVG). At ~40k
    # bipartitions per Compare click the SVG path creates one DOM node
    # per marker and freezes the browser; WebGL renders the same
    # point set in a single canvas frame. Trade-off: ``marker.line``
    # is not supported in WebGL — the white outline around each dot
    # is dropped, but the colour-coded fill is enough to distinguish
    # clade sizes on a dense scatter anyway.
    fig.add_trace(go.Scattergl(
        x=df_plot["freq_1"],
        y=df_plot["freq_2"],
        mode="markers",
        # Only one data trace + the colourbar already labels the axis,
        # so suppress the otherwise meaningless "trace 0" legend chip.
        showlegend=False,
        marker=dict(
            size=8,
            color=df_plot["clade_size"],
            colorscale=_scatter_colorscale(),
            showscale=True,
            colorbar=dict(title=dict(text="Clade size"), thickness=12),
            opacity=0.75,
        ),
        customdata=_scatter_customdata(df_plot),
        hovertemplate=(
            "<b>Clade (%{customdata[1]} tips)</b><br>"
            "Group 1 freq.: %{x:.3f}<br>"
            "Group 2 freq.: %{y:.3f}"
            "%{customdata[3]}<br>"
            "In: %{customdata[2]}"
            "<extra></extra>"
        ),
    ))
    # Trailing click-marker overlay (trace index 1). Empty until the
    # user clicks a point; ``update_click_marker`` Patches its x/y to
    # surround the clicked dot with a hollow red circle. We use
    # ``go.Scatter`` (SVG) for this — only ever one marker, so the
    # SVG cost is negligible, and SVG supports ``marker.line`` for the
    # ring outline (WebGL doesn't).
    fig.add_trace(go.Scatter(
        x=[], y=[],
        mode="markers",
        marker=dict(
            size=16,
            color="rgba(0,0,0,0)",
            line=dict(color="#e63946", width=2.5),
            symbol="circle",
        ),
        hoverinfo="skip",
        showlegend=False,
        name="selected",
    ))
    fig.update_layout(
        template=get_template(),
        xaxis=dict(title=f"Frequency — {label1}", range=[-0.02, 1.02]),
        yaxis=dict(title=f"Frequency — {label2}", range=[-0.02, 1.02]),
        margin=dict(l=60, r=20, t=30, b=50),
        height=450,
        # Pure ``event`` mode — Plotly fires clickData on every click
        # cleanly. We draw the click-marker ourselves via Patch (see
        # ``update_click_marker`` below) rather than relying on the
        # ``+select`` auto-grey, which on Scattergl is intermittent.
        # The ``store_scatter_click`` callback also stamps a nonce so
        # identical click payloads still propagate through dcc.Store.
        # dcc.Store.
        clickmode="event",
        uirevision="clade-freq-scatter",
    )
    return fig


def _parse_slider_range(
    value: Any,
    *,
    default_min: int | float,
    default_max: int | float | None,
    cast: type[int] | type[float],
) -> tuple[int | float, int | float | None]:
    """Normalize a RangeSlider ``[lo, hi]`` pair (or scalar fallback) to ``(lo, hi)``."""
    raw_lo, raw_hi = (value[0], value[1]) if isinstance(value, (list, tuple)) and len(value) == 2 else (value, None)
    try:
        lo = cast(raw_lo) if raw_lo is not None else default_min
        hi = cast(raw_hi) if raw_hi is not None else default_max
    except (TypeError, ValueError):
        return default_min, default_max
    return (hi, lo) if (hi is not None and lo > hi) else (lo, hi)


def _clade_size_slider_marks(max_size: int) -> list[dict[str, Any]]:
    """Build evenly spaced, non-overlapping integer marks for ``[2, max_size]``."""
    hi = max(3, int(max_size))
    if hi <= 6:
        ticks = (2, hi)
    elif hi <= 15:
        ticks = (2, round((2 + hi) / 2), hi)
    else:
        ticks = (2, round(2 + (hi - 2) / 3), round(2 + 2 * (hi - 2) / 3), hi)
    return [{"value": v, "label": str(v)} for v in ticks]


def _filter_clade_frequency_frame(
    frame: pd.DataFrame,
    *,
    min_clade_size: int,
    exclusive_only: bool,
    color_by: str = "clade_size",
    min_instability: float = 0.0,
    max_clade_size: int | None = None,
    max_instability: float | None = None,
) -> pd.DataFrame:
    """Apply the user-facing scatter filters to comparison records."""
    if frame.empty:
        return frame
    if color_by == "clade_instability" and "clade_instability" in frame.columns:
        instab = pd.to_numeric(frame["clade_instability"], errors="coerce")
        lo = float(min_instability)
        visible = (
            (frame["clade_size"] >= 2)
            & instab.notna()
            & (instab >= lo - 1e-9)
        )
        if max_instability is not None:
            visible &= instab <= float(max_instability) + 1e-9
    else:
        visible = frame["clade_size"] >= int(min_clade_size)
        if max_clade_size is not None:
            visible &= frame["clade_size"] <= int(max_clade_size)
    if exclusive_only:
        visible &= frame["in_consensus_tree_1"].ne(
            frame["in_consensus_tree_2"]
        )
    return frame.loc[visible]


_TIP_FOOTER_DEFAULT_HINT = (
    "Click ⊙ on any taxon to highlight its jump in the tanglegram and filter "
    "the scatter to clades containing it."
)


def _build_scatter_patch(
    store_data,
    *,
    color_by,
    clade_size_range,
    instability_range,
    exclusive_only,
    tip_taxon: str | None = None,
    resolution: dict[int, Any] | None = None,
    click_data: dict[str, Any] | None = None,
    matching_columns: set[int] | None = None,
) -> tuple[Patch, int]:
    """Build a Patch updating scatter trace 0 (points/color) and trace 1 (ring)."""
    df = pd.DataFrame(store_data)
    has_instab_col = (
        "clade_instability" in df.columns
        and pd.to_numeric(df["clade_instability"], errors="coerce").notna().any()
    )
    mode = (
        "clade_instability"
        if color_by == "clade_instability" and has_instab_col
        else "clade_size"
    )
    min_size, max_size = _parse_slider_range(
        clade_size_range, default_min=2, default_max=None, cast=int
    )
    min_instab, max_instab = _parse_slider_range(
        instability_range, default_min=0.0, default_max=1.0, cast=float
    )
    df_plot = _filter_clade_frequency_frame(
        df,
        min_clade_size=int(min_size),
        max_clade_size=int(max_size) if max_size is not None else None,
        exclusive_only=bool(exclusive_only),
        color_by=mode,
        min_instability=float(min_instab),
        max_instability=float(max_instab) if max_instab is not None else None,
    )
    if tip_taxon is not None and resolution is not None and not df_plot.empty:
        if matching_columns is not None:
            keep = [
                (resolution.get(int(sid)) or {}).get("column_j") in matching_columns
                for sid in df_plot["split_id"]
            ]
        else:
            keep = [
                tip_taxon in (resolution.get(int(sid)) or {}).get("tip_names", ())
                for sid in df_plot["split_id"]
            ]
        df_plot = df_plot.loc[keep]

    patch = Patch()
    patch["data"][0]["x"] = df_plot["freq_1"].tolist()
    patch["data"][0]["y"] = df_plot["freq_2"].tolist()
    patch["data"][0]["customdata"] = _scatter_customdata(df_plot)
    is_instab = mode == "clade_instability"
    patch["data"][0]["marker"]["color"] = (
        df_plot["clade_instability"].astype(float).tolist() if is_instab else df_plot["clade_size"].tolist()
    )
    patch["data"][0]["marker"]["colorbar"]["title"]["text"] = "Instability" if is_instab else "Clade size"
    patch["data"][0]["marker"]["cauto"] = not is_instab
    patch["data"][0]["marker"]["cmin"] = 0.0 if is_instab else None
    patch["data"][0]["marker"]["cmax"] = 1.0 if is_instab else None
    ring_x: list[float] = []
    ring_y: list[float] = []
    if (
        isinstance(click_data, dict)
        and click_data.get("kind", "clade") == "clade"
        and click_data.get("split_id") is not None
        and not df_plot.empty
        and bool((df_plot["split_id"] == int(click_data["split_id"])).any())
    ):
        x, y = click_data.get("x"), click_data.get("y")
        if x is not None and y is not None:
            ring_x, ring_y = [x], [y]
    patch["data"][1]["x"] = ring_x
    patch["data"][1]["y"] = ring_y
    return patch, len(df_plot)


def _dsis_pill_class(value: float) -> str:
    tier = "red" if value >= 0.40 else ("amber" if value >= 0.10 else "neutral")
    return f"tt-dsis-pill tt-dsis-{tier}"


_TIP_SORT_KEYS = {
    "taxon": lambda r: str(r["taxon"]).lower(),
    "combined_instability": lambda r: (-float(r["combined_instability"]), -float(r["d_sis"]), str(r["taxon"])),
    "instab_1": lambda r: (-float(r["instab_1"]), -float(r["d_sis"]), str(r["taxon"])),
    "instab_2": lambda r: (-float(r["instab_2"]), -float(r["d_sis"]), str(r["taxon"])),
    "d_sis": lambda r: (-float(r["d_sis"]), -float(r["combined_instability"]), str(r["taxon"])),
}


def _sort_tip_rows(tip_rows: list[dict[str, Any]], sort_by: str | None) -> list[dict[str, Any]]:
    return sorted(tip_rows, key=_TIP_SORT_KEYS.get(sort_by or "d_sis", _TIP_SORT_KEYS["d_sis"]))


_TIP_TABLE_COLGROUP = html.Colgroup([
    html.Col(),
    *(html.Col(className=cls) for cls in (
        "tt-tip-col-num", "tt-tip-col-num", "tt-tip-col-comb",
        "tt-tip-col-dsis", "tt-tip-col-r2", "tt-tip-col-action",
    )),
])

_TIP_TABLE_THEAD = dmc.TableThead([
    html.Tr([
        html.Th("Taxon", rowSpan=2, className="tt-tip-th-bottom"),
        html.Th(
            html.Span(["N", html.Sub("eff")], className="tt-tip-ngroup-rule", title="Effective number of disjoint sisters: 1 / (1 - I)"),
            colSpan=3, className="tt-tip-th-ngroup",
        ),
        html.Th(html.Span(["D", html.Sub("sis")], title="Net Sister Dissimilarity Coefficient (0–1)"), rowSpan=2, className="tt-tip-col-dsis tt-tip-th-bottom"),
        html.Th(html.Span("Group %", title="% of total instability explained by differences between the two groups."), rowSpan=2, className="tt-tip-col-r2 tt-tip-th-bottom"),
        html.Th("", rowSpan=2, className="tt-tip-col-action"),
    ], className="tt-tip-thead-group"),
    html.Tr([
        html.Th(html.Span(lbl, title=tip), className=f"{cls} tt-tip-th-sub")
        for lbl, tip, cls in (
            ("G1", "Effective disjoint sisters in Group 1", "tt-tip-col-num"),
            ("G2", "Effective disjoint sisters in Group 2", "tt-tip-col-num"),
            ("Comb", "Effective disjoint sisters across pooled G1 ∪ G2", "tt-tip-col-comb"),
        )
    ]),
])

_TIP_UNAVAILABLE_STATE = html.Div([
    icon("tabler:info-circle", size=24, style={"opacity": 0.6}),
    dmc.Text("Tip Instability Unavailable", fw=600, size="sm"),
    dmc.Text(
        "Immediate sister-clade Jaccard instability requires strictly binary rooted trees "
        "with persisted RootedFactsSnapshot splits. Unrooted bipartition scatter and "
        "tanglegram views remain active.",
        size="xs", c="dimmed",
    ),
], className="tt-tip-instability-empty")


def _tip_detail_footer(selected_row: dict[str, Any] | None):
    if selected_row is None:
        return dmc.Text(_TIP_FOOTER_DEFAULT_HINT, size="xs", c="dimmed")
    p1_pct = round(float(selected_row.get("p_cherry_1", 0.0)) * 100)
    p2_pct = round(float(selected_row.get("p_cherry_2", 0.0)) * 100)
    n_sis = int(selected_row.get("n_sisters_comb", 0))
    n_eff_comb = resolve_n_eff(
        selected_row.get("n_eff_comb"), selected_row.get("combined_instability", 0.0)
    )
    return html.Div(
        [
            dmc.Group(
                [
                    html.Span(
                        [
                            html.Strong("Selected: "),
                            html.Span(
                                selected_row["taxon"],
                                style={"fontFamily": "var(--mantine-font-family-monospace)", "fontWeight": 600, "color": "#e63946"},
                            ),
                        ]
                    ),
                    dmc.Text(
                        f"{n_sis} distinct sisters ({_format_neff(n_eff_comb)} eff.) · "
                        f"Cherry: {p1_pct}% (G1) / {p2_pct}% (G2)",
                        size="xs",
                        c="dimmed",
                    ),
                ],
                justify="space-between",
                gap="xs",
                wrap="wrap",
            ),
            html.Div(
                _g1_g2_sister_spans(
                    str(selected_row.get("top_sister_1", "—")),
                    str(selected_row.get("top_sister_2", "—")),
                ),
                style={"marginTop": "2px", "overflowWrap": "anywhere"},
            ),
        ]
    )


@dataclass(frozen=True, slots=True)
class _CladeComparisonFinalizationContext:
    source_distmat: str
    uid_1: str
    uid_2: str
    label_1: str
    label_2: str
    consensus_columns_1: frozenset[int]
    consensus_columns_2: frozenset[int]
    min_clade_size: int
    exclusive_only: bool
    max_clade_size: int | None = None


def _cached_counts_for_columns(entry, columns):
    """Return a compact count slice or ``None`` for the worker fallback."""
    counts = entry.get("counts")
    n_trees = int(entry.get("n_trees") or 0)
    if counts is None or n_trees <= 0:
        return None, 0
    values = np.asarray(counts)
    if values.ndim != 1:
        raise ValueError("cached clade counts must be one-dimensional")
    if columns and columns[-1] >= len(values):
        raise ValueError("consensus-tree clade column is outside cached counts")
    return values[columns].astype(np.int64, copy=False).tolist(), n_trees


def _records_from_store(store_data: Any) -> list[dict[str, Any]] | None:
    """Accept either legacy inline record lists or a lightweight result-key ref."""
    if isinstance(store_data, list):
        return store_data or None
    if isinstance(store_data, dict) and store_data.get("result_key"):
        cached = state.get_clade_frequency_result(store_data["result_key"])
        if cached is not None:
            return cached.get("records") or None
    return None


def _open_clade_catalog_arrays(snap: Any, leaf_names: list[str] | None = None):
    """Load only clade-catalog arrays (skipping clade_columns, heights, splits)."""
    prefix = (
        "rooted_facts"
        if "rooted_facts_format_version" in snap.files
        else "sparse_snapshot"
    )
    leaves = (
        leaf_names
        if leaf_names is not None
        else [str(x).strip("'\"") for x in snap[f"{prefix}_leaf_names"]]
    )
    return leaves, snap[f"{prefix}_packed_clades"]


def _decode_clade_tip_names(
    source_distmat: str,
    column_j: int,
    *,
    leaf_names: list[str] | None = None,
) -> frozenset[str]:
    """Decode one clicked clade column to its taxon-name frozenset lazily."""
    snap_path = state.get_snapshots_path(source_distmat)
    with np.load(snap_path, allow_pickle=False) as snap:
        leaves, data = _open_clade_catalog_arrays(snap, leaf_names=leaf_names)
        row_bytes = np.asarray(data[int(column_j)], dtype=np.uint8)
        indices = np.flatnonzero(
            np.unpackbits(row_bytes, bitorder="little")[: len(leaves)]
        ).tolist()
    return frozenset(leaves[idx] for idx in indices)


def _columns_containing_taxon(
    source_distmat: str,
    columns: list[int],
    tip_taxon: str,
    *,
    leaf_names: list[str] | None = None,
) -> set[int]:
    """Return the subset of ``columns`` containing ``tip_taxon`` without decoding tuples."""
    if not columns:
        return set()
    snap_path = state.get_snapshots_path(source_distmat)
    with np.load(snap_path, allow_pickle=False) as snap:
        leaves, data = _open_clade_catalog_arrays(snap, leaf_names=leaf_names)
        try:
            taxon_idx = leaves.index(tip_taxon)
        except ValueError:
            return set()
        cols_arr = np.asarray(columns, dtype=np.intp)
        member = ((data[cols_arr, taxon_idx >> 3] >> (taxon_idx & 7)) & 1) != 0
    return {int(col) for col in cols_arr[member].tolist()}


def _matching_columns_for_tip(
    cached: dict[str, Any],
    tip_taxon: str,
) -> set[int] | None:
    """Return lazy column matches for ``tip_taxon``, or ``None`` if eagerly decoded."""
    tip_cache = cached.get("tip_filter_cache")
    if isinstance(tip_cache, dict) and tip_taxon in tip_cache:
        return tip_cache[tip_taxon]
    resolution = cached.get("resolution") or {}
    if not any(
        isinstance(entry, dict) and entry.get("tip_names") is None
        for entry in resolution.values()
    ):
        return None
    source_distmat = cached.get("source_distmat")
    all_cols = [
        int(entry["column_j"])
        for entry in resolution.values()
        if isinstance(entry, dict) and "column_j" in entry
    ]
    matches = (
        _columns_containing_taxon(
            str(source_distmat),
            all_cols,
            tip_taxon,
            leaf_names=cached.get("leaf_names"),
        )
        if source_distmat
        else set()
    )
    cached.setdefault("tip_filter_cache", {})[tip_taxon] = matches
    return matches


def _finalize_clade_comparison_job(
    ref: JobRef,
    result: Any,
    *,
    context: _CladeComparisonFinalizationContext,
) -> dict[str, Any]:
    """Publish compact scatter data and its server-side click resolution."""
    if not isinstance(result, dict):
        raise TypeError("clade-frequency worker returned a non-mapping result")
    rows = result.get("rows")
    leaf_names = result.get("leaf_names")
    if not isinstance(rows, list) or not isinstance(leaf_names, list):
        raise TypeError("clade-frequency worker returned an invalid payload")

    records = []
    resolution = {}
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("clade-frequency row must be a mapping")
        column_j = int(row["column_j"])
        clade_size = int(row["clade_size"])
        if clade_size < 2:
            # Singletons live exclusively in the Tip Instability Table.
            continue
        in_1 = column_j in context.consensus_columns_1
        in_2 = column_j in context.consensus_columns_2
        if not (in_1 or in_2):
            continue
        if in_1 and in_2:
            membership = "both consensus trees"
        elif in_1:
            membership = f"{context.label_1} only"
        else:
            membership = f"{context.label_2} only"

        raw_split_key = row.get("split_key")
        if raw_split_key is not None:
            split_key = tuple(int(index) for index in raw_split_key)
            try:
                tip_names: frozenset[str] | None = frozenset(
                    str(leaf_names[index]) for index in split_key
                )
            except IndexError as exc:
                raise ValueError(
                    "clade-frequency split references an unknown leaf index"
                ) from exc
        else:
            tip_names = None

        clade_instab = row.get("clade_instability")
        split_id = len(records)
        records.append(
            {
                "split_id": split_id,
                "freq_1": float(row["freq_1"]),
                "freq_2": float(row["freq_2"]),
                "clade_size": clade_size,
                "in_consensus_tree_1": in_1,
                "in_consensus_tree_2": in_2,
                "consensus_tree_membership": membership,
                "clade_instability": (
                    float(clade_instab) if clade_instab is not None else None
                ),
                "instability_hover": _format_instability_hover(
                    clade_instab,
                    row.get("d_sis"),
                    instab_1=row.get("instab_1"),
                    instab_2=row.get("instab_2"),
                    n_eff_comb=row.get("n_eff_comb"),
                    n_eff_1=row.get("n_eff_1"),
                    n_eff_2=row.get("n_eff_2"),
                ),
            }
        )
        resolution[split_id] = {
            "source_distmat": context.source_distmat,
            "column_j": column_j,
            "tip_names": tip_names,
        }

    if not records:
        raise ValueError(
            "None of the selected consensus-tree clades are available to plot"
        )
    frame = pd.DataFrame(records)
    plotted = _filter_clade_frequency_frame(
        frame,
        min_clade_size=context.min_clade_size,
        max_clade_size=context.max_clade_size,
        exclusive_only=context.exclusive_only,
    )
    figure = _build_scatter_fig(plotted, context.label_1, context.label_2)
    tip_rows = list(result.get("tip_rows") or [])
    has_instability = bool(result.get("has_instability") and tip_rows)
    state.store_clade_frequency_result(
        ref.job_id,
        {
            "records": records,
            "resolution": resolution,
            "leaf_names": [str(name) for name in leaf_names],
            "source_distmat": context.source_distmat,
            "figure": figure.to_dict(),
            "pair": (context.uid_1, context.uid_2),
            "label_1": context.label_1,
            "label_2": context.label_2,
            "tip_rows": tip_rows,
            "has_instability": has_instability,
        },
    )
    elapsed = float(result.get("elapsed", 0.0))
    snapshot_input_text = {
        "sparse": "generic sparse CSR snapshot",
        "rooted_facts": "rooted facts",
    }.get(
        result.get("snapshot_input_mode"),
        "worker-reported snapshot representation",
    )
    add_log(
        f"Compared {len(records)} consensus-tree clades for "
        f"{context.source_distmat} in {elapsed:.3f}s "
        f"using {snapshot_input_text}."
    )
    return {
        "result_key": ref.job_id,
        "source_distmat": context.source_distmat,
        "label_1": context.label_1,
        "label_2": context.label_2,
        "n_clades": len(records),
        "elapsed": elapsed,
    }


def _resolved_clade(click_data, expected_pair=None):
    """Resolve a browser split ID through its immutable managed result key."""
    if not isinstance(click_data, dict):
        return None
    result_key = click_data.get("result_key")
    split_id = click_data.get("split_id")
    if result_key is None or split_id is None:
        return None
    cached = state.get_clade_frequency_result(result_key)
    if cached is None:
        return None
    if expected_pair is not None and tuple(expected_pair) != tuple(
        cached.get("pair", ())
    ):
        return None
    entry = cached.get("resolution", {}).get(int(split_id))
    if entry is not None and entry.get("tip_names") is None:
        entry["tip_names"] = _decode_clade_tip_names(
            entry["source_distmat"],
            int(entry["column_j"]),
            leaf_names=cached.get("leaf_names"),
        )
    return entry


def register_clade_explore_callbacks():
    # Monotonic counter that gets stamped on every scatter-plot click
    # payload (see ``store_scatter_click`` below). Without a unique
    # value, ``dcc.Store`` deduplicates identical click data and the
    # downstream tanglegram callback doesn't fire — producing the
    # "first click does nothing, second click works" behaviour.
    _click_counter = 0

    # ─── Clade Exploration RF Matrix selector ──────────────────────────
    # The tab's own matrix dropdown — clade-frequency comparison only
    # makes sense between consensus trees computed from the same RF matrix, so the
    # consensus tree table and the Compare dropdowns below all condition on it.
    # Mirrors the Diagnostics tab's selector; both are fed by the
    # shared ``distmat-store``.
    @callback(
        Output("clade-distmat-select", "data"),
        Output("clade-distmat-select", "value"),
        Output("clade-distmat-info", "children"),
        Input("distmat-store", "data"),
        State("clade-distmat-select", "value"),
    )
    def populate_clade_distmat_select(distmat_data, current_value):
        if not distmat_data:
            return [], None, ""
        options = [
            {"value": k,
             "label": (
                 f"{k} ({v.get('n_trees', '?')} trees, "
                 f"{'rooted' if v.get('is_rooted', True) else 'unrooted'})"
             )}
            for k, v in distmat_data.items()
        ]
        # Keep the user's pick if it's still around; otherwise default to
        # the most recently registered matrix.
        new_value = (
            current_value
            if current_value and current_value in distmat_data
            else list(distmat_data.keys())[-1]
        )
        meta = distmat_data.get(new_value, {})
        groups_per_file = meta.get("groups_per_file", {})
        n_runs = len({g for groups in groups_per_file.values() for g in groups})
        info = dmc.Group([
            dmc.Badge(f"{meta.get('n_trees', '?')} trees",
                      variant="light", color="grape", size="sm"),
            dmc.Badge(f"{n_runs} runs",
                      variant="light", color="teal", size="sm"),
        ], gap="xs")
        return options, new_value, info

    # ─── consensus trees registered for the selected matrix ──────────────────
    # Lists the consensus trees registered against the currently-selected RF
    # matrix, split into "Between-runs" and "Within-run" sub-tables.
    # Hidden when no consensus trees match the active matrix.
    @callback(
        Output("clade-consensus-tree-title", "children"),
        Output("clade-consensus-tree-list", "children"),
        Output("clade-consensus-tree-paper", "style"),
        Input("consensus-tree-registry-store", "data"),
        Input("clade-distmat-select", "value"),
    )
    def render_clade_consensus_tree_panel(registry, selected_matrix):
        from .consensus_tree_list import _table_for
        if not registry or not selected_matrix:
            return html.Div(), html.Div(), {"display": "none"}
        matched = [e for e in registry
                   if e.get("source_distmat") == selected_matrix]
        if not matched:
            return html.Div(), html.Div(), {"display": "none"}
        title = dmc.Title(f"Consensus trees for {selected_matrix}", order=5)
        table = _table_for(matched, show_mode=True, source="clade")
        return title, table, {}

    # ------ Empty-state notice: visible only while the consensus tree registry is
    # wholly empty, hidden as soon as any consensus tree exists. Registry-only (not
    # matrix-scoped), unlike ``render_clade_consensus_tree_panel`` above.

    @callback(
        Output("clade-consensus-tree-empty-paper", "style"),
        Input("consensus-tree-registry-store", "data"),
    )
    def toggle_clade_consensus_tree_empty_state(registry):
        # Visible branch keeps textAlign so the rewrite doesn't drop the
        # centering baked into the Paper's style prop.
        return {"display": "none"} if registry else {"textAlign": "center"}

    # ------ Hide the Clade Frequency panel when the consensus tree registry is
    # empty (covers the "user deleted every consensus tree" case — the other two
    # writers, Compare-button success and Clear-Data, handle the show
    # and full-reset paths respectively). ``no_update`` when there are
    # still consensus trees so we never fight the Compare path that just opened
    # the panel.

    @callback(
        Output("clade-freq-output-paper", "style", allow_duplicate=True),
        Input("consensus-tree-registry-store", "data"),
        prevent_initial_call=True,
    )
    def hide_clade_freq_when_no_consensus_trees(registry):
        if registry:
            return no_update
        return {"display": "none"}

    # ------ Clade Frequency Comparison: populate dropdowns ------

    @callback(
        Output("clade-freq-consensus-tree-select-1", "data"),
        Output("clade-freq-consensus-tree-select-1", "disabled"),
        Output("clade-freq-consensus-tree-select-1", "value", allow_duplicate=True),
        Output("clade-freq-consensus-tree-select-2", "data"),
        Output("clade-freq-consensus-tree-select-2", "disabled"),
        Output("clade-freq-consensus-tree-select-2", "value", allow_duplicate=True),
        Input("consensus-tree-registry-store", "data"),
        Input("clade-distmat-select", "value"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        prevent_initial_call=True,
    )
    def populate_consensus_tree_selects(registry, selected_matrix, sel1, sel2):
        """Rebuild the consensus-tree dropdown options whenever a new consensus tree is
        saved OR the active distmat changes.

        **Filtered by the active distmat**: clade-frequency comparison
        only makes sense between consensus trees computed from the SAME RF matrix
        (= same trees, same column basis in the rooted-clade presence
        table). Showing consensus trees from other matrices in the dropdowns would
        let the user pick a meaningless cross-matrix pair, so we
        restrict each dropdown's options to ``e["source_distmat"] ==
        selected_matrix``.

        When the user switches the active distmat, any selection that
        no longer belongs to the new matrix is cleared so the Compare
        button doesn't fire on a phantom pair.
        """
        if not registry or not selected_matrix:
            return [], True, None, [], True, None

        matched = [
            e for e in registry
            if e.get("source_distmat") == selected_matrix
        ]
        if not matched:
            return [], True, None, [], True, None

        options = [
            {
                "value": e["uuid"],
                "label": f"{e['name']}  ({e['n_trees']} trees)",
            }
            for e in matched
        ]
        valid_uids = {e["uuid"] for e in matched}
        new_sel1 = sel1 if sel1 in valid_uids else None
        new_sel2 = sel2 if sel2 in valid_uids else None
        return options, False, new_sel1, options, False, new_sel2

    # ------ Clade Frequency Comparison: toggle sliders & filter scatter ------

    @callback(
        Output("clade-freq-size-slider-wrap", "style"),
        Output("clade-freq-instability-slider-wrap", "style"),
        Input("clade-freq-color-by", "value"),
    )
    def toggle_clade_freq_slider_wrappers(color_by):
        if color_by == "clade_instability":
            return {"display": "none"}, {}
        return {}, {"display": "none"}

    @callback(
        Output("clade-freq-scatter", "figure", allow_duplicate=True),
        Output("clade-freq-tip-filter-banner", "style"),
        Output("clade-freq-tip-filter-banner-text", "children"),
        Input("clade-freq-color-by", "value"),
        Input("clade-freq-min-clade-size", "value"),
        Input("clade-freq-min-instability", "value"),
        Input("clade-freq-exclusive-only", "checked"),
        Input("tip-instability-filter-store", "data"),
        State("clade-freq-data-store", "data"),
        State("clade-freq-click-store", "data"),
        prevent_initial_call=True,
    )
    def filter_clade_freq_plot(
        color_by,
        clade_size_range,
        instability_range,
        exclusive_only,
        tip_filter,
        store_data,
        click_data,
    ):
        """Patch scatter ``data[0]`` and tip-filter banner, stacking tip + control filters."""
        hide_banner = {"display": "none"}
        records = _records_from_store(store_data)
        if not records:
            return no_update, hide_banner, ""

        tip_taxon = None
        resolution = None
        matching_columns = None
        if isinstance(tip_filter, dict) and tip_filter.get("taxon"):
            cached = state.get_clade_frequency_result(tip_filter.get("result_key"))
            if cached is not None:
                tip_taxon = str(tip_filter["taxon"])
                resolution = cached.get("resolution", {})
                matching_columns = _matching_columns_for_tip(cached, tip_taxon)

        patch, n_shown = _build_scatter_patch(
            records,
            color_by=color_by,
            clade_size_range=clade_size_range,
            instability_range=instability_range,
            exclusive_only=exclusive_only,
            tip_taxon=tip_taxon,
            resolution=resolution,
            click_data=click_data,
            matching_columns=matching_columns,
        )
        if tip_taxon is None:
            return patch, hide_banner, ""
        if n_shown:
            banner_text = (
                f"Showing {n_shown} clade"
                f"{'s' if n_shown != 1 else ''} containing {tip_taxon}"
            )
        else:
            banner_text = f"No clades contain {tip_taxon} under current filter"
        return patch, {}, banner_text

    @callback(
        Output("clade-freq-min-clade-size", "max"),
        Output("clade-freq-min-clade-size", "marks"),
        Output("clade-freq-min-clade-size", "value"),
        Input("clade-freq-result-key-store", "data"),
        State("clade-freq-min-clade-size", "value"),
        State("clade-freq-min-clade-size", "max"),
        prevent_initial_call=True,
    )
    def sync_clade_size_slider_bounds(result_key, current_value, current_max):
        """Fit the clade-size RangeSlider ceiling to the active comparison's largest clade."""
        cached = state.get_clade_frequency_result(result_key) if result_key else None
        records = (cached or {}).get("records") or []
        if not records:
            return no_update, no_update, no_update

        data_max = max(int(r["clade_size"]) for r in records)
        new_max = max(3, data_max)
        marks = _clade_size_slider_marks(new_max)

        cur_lo, cur_hi = _parse_slider_range(
            current_value, default_min=2, default_max=new_max, cast=int
        )
        old_max = int(current_max) if current_max is not None else new_max
        at_ceiling = cur_hi is None or cur_hi >= old_max

        new_lo = max(2, int(cur_lo))
        if new_lo > data_max:
            new_lo = 2
        new_hi = new_max if at_ceiling else min(max(new_lo, int(cur_hi)), new_max)
        new_value = [new_lo, new_hi]

        out_max = no_update if current_max == new_max else new_max
        out_val = (
            no_update
            if isinstance(current_value, (list, tuple))
            and list(current_value) == new_value
            else new_value
        )
        return out_max, marks, out_val

    # ------ Tip Instability Table: reactive sync, render, pagination, TSV ------

    @callback(
        Output("clade-freq-color-by", "data"),
        Output("clade-freq-color-by", "value"),
        Output("clade-freq-color-by-tooltip", "disabled"),
        Output("tip-instability-sort", "value"),
        Output("tip-instability-search", "value"),
        Output("tip-instability-limit-store", "data", allow_duplicate=True),
        Output("tip-instability-filter-store", "data", allow_duplicate=True),
        Output("tip-instability-export-btn", "disabled"),
        Output("tip-instability-controls", "style"),
        Input("clade-freq-result-key-store", "data"),
        State("clade-freq-color-by", "value"),
        prevent_initial_call=True,
    )
    def sync_instability_controls_on_result(result_key, current_color_by):
        """Sync dropdown availability, default sort, and resets on Compare/Clear."""
        cached = state.get_clade_frequency_result(result_key) if result_key else None
        has_instab = bool(cached and cached.get("has_instability"))
        color_options = [
            {"value": "clade_size", "label": "Clade size"},
            {
                "value": "clade_instability",
                "label": "Clade instability",
                "disabled": not has_instab,
            },
        ]
        # Always start/reset to Clade size so freshly built scatter matches dropdown.
        color_value = no_update if current_color_by == "clade_size" else "clade_size"
        tooltip_disabled = has_instab or cached is None

        default_sort = "d_sis"
        if has_instab:
            tip_rows = cached.get("tip_rows") or []
            max_dsis = max((float(r["d_sis"]) for r in tip_rows), default=0.0)
            if max_dsis <= 1e-12:
                default_sort = "combined_instability"

        controls_style = {} if has_instab else {"display": "none"}
        return (
            color_options,
            color_value,
            tooltip_disabled,
            default_sort,
            "",
            50,
            None,
            not has_instab,
            controls_style,
        )

    @callback(
        Output("tip-instability-limit-store", "data", allow_duplicate=True),
        Input("tip-instability-show-more", "n_clicks"),
        State("tip-instability-limit-store", "data"),
        prevent_initial_call=True,
    )
    def bump_tip_instability_limit(n_clicks, current_limit):
        if not n_clicks:
            return no_update
        return int(current_limit or 50) + 50

    @callback(
        Output("tip-instability-table-body", "children"),
        Output("tip-instability-badge", "children"),
        Output("tip-instability-badge", "style"),
        Output("tip-instability-summary", "children"),
        Output("tip-instability-show-more", "style"),
        Output("tip-instability-detail-footer", "children"),
        Input("clade-freq-result-key-store", "data"),
        Input("tip-instability-search", "value"),
        Input("tip-instability-sort", "value"),
        Input("tip-instability-limit-store", "data"),
        Input("tip-instability-filter-store", "data"),
        prevent_initial_call=True,
    )
    def render_tip_instability_table(
        result_key,
        search_text,
        sort_by,
        limit,
        tip_filter,
    ):
        cached = state.get_clade_frequency_result(result_key) if result_key else None
        if cached is None:
            return (
                "",
                "",
                {"display": "none"},
                "",
                {"display": "none"},
                _tip_detail_footer(None),
            )

        if not cached.get("has_instability"):
            return _TIP_UNAVAILABLE_STATE, "", {"display": "none"}, "", {"display": "none"}, ""

        tip_rows = cached.get("tip_rows") or []
        n_dsis = sum(1 for r in tip_rows if float(r["d_sis"]) > 0.05)
        n_unstable = sum(
            1 for r in tip_rows
            if (resolve_n_eff(r.get("n_eff_comb"), r.get("combined_instability", 0.0)) or 1.0) > 1.5
        )
        badge_text = (
            f"{n_dsis} D_sis > 0.05" if n_dsis else (f"{n_unstable} unstable" if n_unstable else "stable")
        )

        query = (search_text or "").strip().lower()
        filtered = [r for r in tip_rows if query in str(r["taxon"]).lower()] if query else tip_rows
        ordered = _sort_tip_rows(filtered, sort_by)
        shown = ordered[: max(50, int(limit or 50))]

        selected_taxon = (
            tip_filter.get("taxon")
            if isinstance(tip_filter, dict) and tip_filter.get("result_key") == result_key
            else None
        )
        selected_row = (
            next((r for r in tip_rows if r["taxon"] == selected_taxon), None)
            if selected_taxon else None
        )

        body_rows = []
        for row in shown:
            taxon = str(row["taxon"])
            is_selected = taxon == selected_taxon
            dsis_val = float(row["d_sis"])
            neff_1 = resolve_n_eff(row.get("n_eff_1"), row.get("instab_1", 0.0))
            neff_2 = resolve_n_eff(row.get("n_eff_2"), row.get("instab_2", 0.0))
            neff_comb = resolve_n_eff(row.get("n_eff_comb"), row.get("combined_instability", 0.0))
            r2_val = resolve_r2_sis(row)
            r2_cls = "tt-tip-col-r2 tt-r2-muted" if (r2_val is None or dsis_val <= 0.05) else "tt-tip-col-r2"
            body_rows.append(
                dmc.TableTr(
                    [
                        dmc.TableTd(html.Span(taxon, className="tt-tip-taxon-text", title=taxon)),
                        dmc.TableTd(_format_neff(neff_1), className="tt-tip-col-num"),
                        dmc.TableTd(_format_neff(neff_2), className="tt-tip-col-num"),
                        dmc.TableTd(_format_neff(neff_comb), className="tt-tip-col-comb"),
                        dmc.TableTd(
                            html.Span(f"{dsis_val:.2f}", className=_dsis_pill_class(dsis_val)),
                            className="tt-tip-col-dsis",
                        ),
                        dmc.TableTd(_format_r2_pct(r2_val), className=r2_cls),
                        dmc.TableTd(
                            dmc.ActionIcon(
                                "⊙",
                                id={"type": "tip-instability-focus", "taxon": taxon},
                                size="xs",
                                variant="filled" if is_selected else "subtle",
                                color="red" if is_selected else "gray",
                                **{"aria-label": f"Focus {taxon}"},
                            ),
                            className="tt-tip-col-action",
                        ),
                    ],
                    className="tt-tip-row-selected" if is_selected else "",
                )
            )

        if body_rows:
            table = dmc.Table(
                [_TIP_TABLE_COLGROUP, _TIP_TABLE_THEAD, dmc.TableTbody(body_rows)],
                className="tt-tip-instability-table",
                highlightOnHover=True,
            )
            summary = (
                f"Showing {len(shown)} of {len(ordered)} tips · "
                f"{n_dsis} with D_sis > 0.05 · {n_unstable} with N_comb > 1.5"
            )
        else:
            table = dmc.Text(
                f"No taxa matching '{(search_text or '').strip()}'.",
                size="xs", c="dimmed", ta="center", mt="md",
            )
            summary = f"0 of {len(tip_rows)} tips"

        show_more_style = {} if len(shown) < len(ordered) else {"display": "none"}
        return (
            table,
            badge_text,
            {},
            summary,
            show_more_style,
            _tip_detail_footer(selected_row),
        )

    @callback(
        Output("notifications-container", "children", allow_duplicate=True),
        Input("tip-instability-export-btn", "n_clicks"),
        State("clade-freq-result-key-store", "data"),
        prevent_initial_call=True,
    )
    def export_tip_instability_tsv(n_clicks, result_key):
        if not n_clicks or not result_key:
            return no_update
        cached = state.get_clade_frequency_result(result_key)
        if not cached or not cached.get("has_instability"):
            return no_update
        tip_rows = cached.get("tip_rows") or []
        if not tip_rows:
            return no_update
        safe = lambda raw, fallback: (
            re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", str(raw)).strip("_.") or fallback
        )
        label_1 = safe(cached.get("label_1", "G1"), "G1")
        label_2 = safe(cached.get("label_2", "G2"), "G2")
        path = _save_file_dialog(
            default_filename=f"{label_1}_vs_{label_2}_tip_instability.tsv"
        )
        if not path:
            return no_update
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(format_tip_instability_tsv(tip_rows))
        except OSError as exc:
            add_log(f"Failed to export tip instability TSV to {path}: {exc}", "ERROR")
            return dmc.Notification(
                title="Export Failed",
                message=str(exc),
                color="red",
                action="show",
                autoClose=4000,
                id=notif_id(),
            )
        add_log(f"Exported tip instability ({len(tip_rows)} tips) to {path}")
        return dmc.Notification(
            title="Tip Instability Exported",
            message=f"Saved {len(tip_rows)} tips to {path}",
            color="green",
            action="show",
            autoClose=3000,
            id=notif_id(),
        )

    # ------ Clade Frequency Comparison: enable Compare button ------

    @callback(
        Output("clade-freq-compare-button", "disabled"),
        Input("clade-freq-consensus-tree-select-1", "value"),
        Input("clade-freq-consensus-tree-select-2", "value"),
        Input("compute-busy-store", "data"),
    )
    def toggle_compare_button(uid1, uid2, compute_busy):
        """Enable the Compare button only when both dropdowns have a selection."""
        return bool(is_compute_busy(compute_busy) or not (uid1 and uid2))

    # ------ Clade Frequency Comparison: compute and plot ------

    @callback(
        Output("clade-freq-plot", "children", allow_duplicate=True),
        Output("clade-freq-data-store", "data", allow_duplicate=True),
        Output("clade-freq-output-paper", "style", allow_duplicate=True),
        Output("clade-freq-compare-button", "disabled", allow_duplicate=True),
        Output("clade-freq-job-store", "data"),
        Output("clade-freq-result-key-store", "data", allow_duplicate=True),
        Output("clade-freq-click-store", "data", allow_duplicate=True),
        Input("clade-freq-compare-button", "n_clicks"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        State("clade-freq-min-clade-size", "value"),
        State("clade-freq-exclusive-only", "checked"),
        State("clade-freq-min-clade-size", "max"),
        prevent_initial_call=True,
    )
    def compute_and_plot_clade_frequencies(
        n_clicks,
        uid1,
        uid2,
        clade_size_range,
        exclusive_only,
        clade_size_slider_max=None,
    ):
        """Prepare and submit a selective, process-isolated comparison."""
        if not n_clicks or not uid1 or not uid2:
            return (no_update,) * 7

        def error(message):
            return (
                dmc.Text(message, c="red", size="sm"),
                no_update,
                {},
                False,
                no_update,
                no_update,
                no_update,
            )

        entry1 = state.get_consensus_tree_registry_entry(uid1)
        entry2 = state.get_consensus_tree_registry_entry(uid2)

        if entry1 is None or entry2 is None:
            return error(
                "One or both selected consensus trees are no longer available. "
                "Please recompute them."
            )

        try:
            source_1 = str(entry1["source_distmat"])
            source_2 = str(entry2["source_distmat"])
            if source_1 != source_2:
                raise ValueError(
                    "Selected consensus trees belong to different RF matrices."
                )
            columns_1 = frozenset(
                int(column)
                for column in (entry1.get("cols_in_consensus_tree") or [])
            )
            columns_2 = frozenset(
                int(column)
                for column in (entry2.get("cols_in_consensus_tree") or [])
            )
            columns = sorted(columns_1 | columns_2)
            if not columns:
                raise ValueError(
                    "Selected consensus trees have no cached clade columns."
                )
            counts_1, n_trees_1 = _cached_counts_for_columns(entry1, columns)
            counts_2, n_trees_2 = _cached_counts_for_columns(entry2, columns)
            needs_fallback = counts_1 is None or counts_2 is None
            distmat_names = state.get_distmat_names(source_1)
            name_to_idx = {str(n): i for i, n in enumerate(distmat_names)}
            row_indices_1 = [
                name_to_idx[str(n)]
                for n in (entry1.get("tree_names") or [])
                if str(n) in name_to_idx
            ] or None
            row_indices_2 = [
                name_to_idx[str(n)]
                for n in (entry2.get("tree_names") or [])
                if str(n) in name_to_idx
            ] or None
            full_names = list(distmat_names) if needs_fallback else None
            snapshots_path = str(state.get_snapshots_path(source_1))
        except (KeyError, ValueError, FileNotFoundError) as exc:
            return error(f"Error preparing clade comparison: {exc}")

        min_size, max_size = _parse_slider_range(
            clade_size_range, default_min=2, default_max=None, cast=int
        )
        min_size = max(1, int(min_size))
        if (
            max_size is not None
            and clade_size_slider_max is not None
            and int(max_size) >= int(clade_size_slider_max)
        ):
            # Right handle sits at the slider ceiling — don't clip larger clades
            # on a newly compared dataset before bounds sync.
            max_size = None
        context = _CladeComparisonFinalizationContext(
            source_distmat=source_1,
            uid_1=str(uid1),
            uid_2=str(uid2),
            label_1=str(entry1["name"]),
            label_2=str(entry2["name"]),
            consensus_columns_1=columns_1,
            consensus_columns_2=columns_2,
            min_clade_size=min_size,
            exclusive_only=bool(exclusive_only),
            max_clade_size=int(max_size) if max_size is not None else None,
        )

        progress_path = str(
            Path(snapshots_path).with_name("clade_compare.progress")
        )
        try:
            Path(progress_path).write_text(
                json.dumps(
                    {"fraction": 0.0, "phase": "starting", "label": "Preparing…"}
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

        try:
            job_ref = job_manager.submit(
                _get_executor(),
                "clade_compare",
                persistent_worker.submit_job,
                "compute_clade_frequencies",
                snapshots_path=snapshots_path,
                columns=columns,
                counts_1=counts_1,
                counts_2=counts_2,
                n_trees_1=n_trees_1,
                n_trees_2=n_trees_2,
                tree_names_1=(
                    list(entry1.get("tree_names") or [])
                    if counts_1 is None
                    else None
                ),
                tree_names_2=(
                    list(entry2.get("tree_names") or [])
                    if counts_2 is None
                    else None
                ),
                full_distmat_names=full_names,
                row_indices_1=row_indices_1,
                row_indices_2=row_indices_2,
                include_split_keys=False,
                progress_path=progress_path,
                metadata={
                    "display_name": "Clade Frequency Comparison",
                    "source_distmat": source_1,
                    "progress_path": progress_path,
                },
                finalizer=partial(
                    _finalize_clade_comparison_job,
                    context=context,
                ),
                cancel_exceptions=(persistent_worker.JobCancelled,),
            )
        except JobBusyError as exc:
            message = (
                f"Another computation ({exc.active.kind.replace('_', ' ').upper()}) "
                "is still finishing. Please wait for it to complete."
            )
            add_log(message, "WARNING")
            return error(message)

        banner = computing_banner(
            title="Comparing Clade Frequencies...",
            message=(
                f"Comparing {len(columns):,} consensus-tree clades in background."
            ),
            which="clade-compare",
            show_progress=True,
        )
        return (
            banner,
            None,
            {},
            True,
            job_ref.as_dict(),
            None,
            None,
        )

    @callback(
        Output("clade-freq-plot", "children", allow_duplicate=True),
        Output("clade-freq-data-store", "data", allow_duplicate=True),
        Output("clade-freq-output-paper", "style", allow_duplicate=True),
        Output("clade-freq-result-key-store", "data", allow_duplicate=True),
        Output("clade-freq-click-store", "data", allow_duplicate=True),
        Output(
            {"type": "compute-terminal-receipt", "kind": "clade-compare"},
            "data",
        ),
        Input("compute-terminal-event-store", "data"),
        Input("clade-freq-job-store", "data"),
        prevent_initial_call=True,
    )
    def render_clade_frequency_terminal_event(terminal_event, job_data):
        event = terminal_event_for_job(
            terminal_event,
            job_data,
            expected_kind="clade_compare",
        )
        if event is None:
            return (no_update,) * 6

        terminal_state = JobState(str(event["state"]))
        payload = event["payload"]
        first_delivery = int(event["delivery_attempt"]) == 1
        store_data = no_update
        result_key = no_update
        if terminal_state is JobState.CANCELLED:
            if first_delivery:
                add_log("Clade comparison cancelled by user.", "WARNING")
            output = dmc.Alert(
                title="Clade comparison cancelled",
                children=dmc.Text("Stopped before completion.", size="sm"),
                color="gray",
                variant="light",
            )
        elif terminal_state is JobState.FAILED:
            message = str(payload.get("message", "Unknown error"))
            if first_delivery:
                add_log(f"Clade comparison failed: {message}", "ERROR")
            output = dmc.Text(
                f"Error computing clade frequencies: {message}",
                c="red",
                size="sm",
            )
        else:
            cached = state.get_clade_frequency_result(
                payload.get("result_key")
            )
            if cached is None:
                output = dmc.Text(
                    "Clade comparison result is no longer available. "
                    "Please recompute it.",
                    c="red",
                    size="sm",
                )
            else:
                result_key = payload["result_key"]
                store_data = {"result_key": result_key}
                output = dcc.Graph(
                    id="clade-freq-scatter",
                    figure=cached["figure"],
                    config={"displayModeBar": False, "doubleClick": "reset"},
                    style={"width": "100%"},
                )

        return (
            output,
            store_data,
            {},
            result_key,
            None,
            terminal_delivery_marker(event),
        )

    @callback(
        Output("clade-freq-click-store", "data"),
        Output("clade-freq-scatter", "clickData"),
        Input("clade-freq-scatter", "clickData"),
        State("clade-freq-result-key-store", "data"),
        State("clade-freq-click-store", "data"),
        State("tip-instability-filter-store", "data"),
        prevent_initial_call=True,
    )
    def store_scatter_click(click_data, result_key, current_click, tip_filter):
        """Forward a scatter click to the click store; clicking the selected dot toggles it off.

        Clears ``clade-freq-scatter.clickData`` back to ``None`` on every handled click
        because Dash's renderer deep-equals ``clickData`` against the previous value and
        otherwise swallows a second click on the exact same dot.
        """
        nonlocal _click_counter
        if not result_key or not click_data or not click_data.get("points"):
            return no_update, no_update
        result_key_s = str(result_key)
        points = click_data["points"]
        point = points[0]
        custom = point.get("customdata")
        if custom is None:
            return no_update, None
        try:
            clicked_split = int(custom[0])
            clicked_size = int(custom[1])
            clicked_x = float(point["x"])
            clicked_y = float(point["y"])
        except (TypeError, ValueError, IndexError, KeyError):
            return no_update, None

        if (
            isinstance(current_click, dict)
            and current_click.get("kind", "clade") == "clade"
            and str(current_click.get("result_key") or "") == result_key_s
            and current_click.get("split_id") is not None
            and any(
                pt.get("customdata")
                and str(pt["customdata"][0]) == str(int(current_click["split_id"]))
                for pt in points
            )
        ):
            if (
                isinstance(tip_filter, dict)
                and tip_filter.get("taxon")
                and str(tip_filter.get("result_key") or "") == result_key_s
            ):
                _click_counter += 1
                return (
                    {
                        "kind": "tip",
                        "taxon": str(tip_filter["taxon"]),
                        "result_key": result_key_s,
                        "_t": _click_counter,
                    },
                    None,
                )
            return None, None

        _click_counter += 1
        return (
            {
                "kind":       "clade",
                "split_id":   clicked_split,
                "clade_size": clicked_size,
                "x":          clicked_x,
                "y":          clicked_y,
                "result_key": result_key_s,
                "_t":         _click_counter,
            },
            None,
        )

    @callback(
        Output("clade-freq-click-store", "data", allow_duplicate=True),
        Output("tip-instability-filter-store", "data", allow_duplicate=True),
        Input({"type": "tip-instability-focus", "taxon": ALL}, "n_clicks"),
        State("clade-freq-result-key-store", "data"),
        State("tip-instability-filter-store", "data"),
        prevent_initial_call=True,
    )
    def select_tip_instability_row(n_clicks_list, result_key, tip_filter):
        """Filter the scatter to a tip and focus it in the tanglegram (or toggle off)."""
        nonlocal _click_counter
        if not n_clicks_list or not result_key:
            return no_update, no_update
        # Pattern-matching ALL inputs fire on table re-renders (search, sort,
        # pagination) with value=None on newly mounted buttons; act only on a
        # real click on the triggered button itself.
        if not ctx.triggered or not ctx.triggered[0].get("value"):
            return no_update, no_update
        triggered = ctx.triggered_id
        if not isinstance(triggered, dict) or triggered.get("type") != "tip-instability-focus":
            return no_update, no_update
        taxon = str(triggered["taxon"])
        if (
            isinstance(tip_filter, dict)
            and tip_filter.get("taxon") == taxon
            and str(tip_filter.get("result_key") or "") == str(result_key)
        ):
            return None, None
        _click_counter += 1
        return (
            {
                "kind": "tip",
                "taxon": taxon,
                "result_key": str(result_key),
                "_t": _click_counter,
            },
            {"taxon": taxon, "result_key": str(result_key)},
        )

    @callback(
        Output("clade-freq-click-store", "data", allow_duplicate=True),
        Output("tip-instability-filter-store", "data", allow_duplicate=True),
        Input("clade-freq-tip-banner-dismiss", "n_clicks"),
        State("clade-freq-click-store", "data"),
        prevent_initial_call=True,
    )
    def dismiss_tip_selection_banner(n_clicks, click_data):
        if not n_clicks:
            return no_update, no_update
        if isinstance(click_data, dict) and click_data.get("kind", "clade") == "clade":
            return no_update, None
        return None, None

    @callback(
        Output("clade-freq-scatter", "figure", allow_duplicate=True),
        Input("clade-freq-click-store", "data"),
        State("clade-freq-data-store", "data"),
        prevent_initial_call=True,
    )
    def update_click_marker(click_data, store_data):
        """Patch only scatter overlay trace 1 (single-clade ring) without altering data[0]."""
        if not _records_from_store(store_data):
            return no_update
        patch = Patch()
        if isinstance(click_data, dict) and click_data.get("kind", "clade") == "clade":
            x = click_data.get("x")
            y = click_data.get("y")
            if x is None or y is None:
                return no_update
            patch["data"][1]["x"] = [x]
            patch["data"][1]["y"] = [y]
            return patch
        patch["data"][1]["x"] = []
        patch["data"][1]["y"] = []
        return patch

    @callback(
        Output("clade-freq-tanglegram", "figure"),
        Output("clade-freq-tanglegram-pair-store", "data"),
        Output("clade-freq-tanglegram-title", "children"),
        Output("tanglegram-complement-toggle", "disabled"),
        Output("tanglegram-clade-toggle", "disabled"),
        Input("clade-freq-click-store", "data"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        State("tanglegram-yscale-slider", "value"),
        State("clade-freq-tanglegram-pair-store", "data"),
        State("tanglegram-complement-toggle", "checked"),
        State("tanglegram-sister-toggle", "checked"),
        State("tanglegram-clade-toggle", "checked"),
        prevent_initial_call=True,
    )
    def draw_tanglegram(
        click_data,
        uid1,
        uid2,
        px_per_tip,
        current_pair,
        complement_on,
        sister_on,
        clade_connect_on=False,
    ):
        """Draw or patch the tanglegram for a clicked clade, selected tip, or dismiss."""
        same_pair = bool(uid1 and uid2 and current_pair == [uid1, uid2])
        if not click_data:
            if not same_pair:
                return no_update, no_update, no_update, False, False
            # Clear dynamic overlays back to the dimmed skeleton on dismiss / filter change.
            return (
                _patch_traces({idx: None for idx in _TANGLEGRAM_DYNAMIC_INDICES}),
                no_update, "", False, False,
            )

        if not uid1 or not uid2:
            return (no_update,) * 5

        layout = _get_tanglegram_layout(uid1, uid2)
        if layout is None:
            return (no_update,) * 5

        tips1, tips2 = layout["tips1"], layout["tips2"]
        right_start = layout["right_start"]
        kind = click_data.get("kind", "clade")

        if kind == "tip":
            cached = state.get_clade_frequency_result(click_data.get("result_key"))
            if cached is None or tuple(cached.get("pair", ())) != (uid1, uid2):
                return (no_update,) * 5
            taxon = str(click_data.get("taxon") or "")
            if not taxon:
                return (no_update,) * 5

            highlight = {taxon}
            conn_tips = highlight
            tip_color = _ROGUE_TIP_ACCENT
            conn_color = _ROGUE_TIP_CONN
            mrca_subtree = _build_tip_branch_trace(taxon, layout)
            mrca_marker = _mrca_diamond_trace([], [], [], _MRCA_MARKER, size=10)
            sister_traces = _tip_sister_overlay_traces(taxon, layout, connect=bool(sister_on))
            comp_traces = _complement_overlay_traces(set(), set(), tips1, tips2)
            tip_row = next((r for r in (cached.get("tip_rows") or []) if r["taxon"] == taxon), None)
            title_children = _tanglegram_tip_title_children(taxon, tip_row)
            clade_only_disabled = True
        else:
            resolved = _resolved_clade(click_data, expected_pair=(uid1, uid2))
            if resolved is None:
                return (no_update,) * 5
            column_j = int(resolved["column_j"])
            highlight = set(resolved["tip_names"])
            conn_tips = highlight if clade_connect_on else set()
            tip_color = _MRCA_MARKER
            conn_color = _MRCA_CONN

            entry1 = state.get_consensus_tree_registry_entry(uid1)
            entry2 = state.get_consensus_tree_registry_entry(uid2)
            in_1 = bool(entry1 and column_j in (entry1.get("cols_in_consensus_tree") or ()))
            in_2 = bool(entry2 and column_j in (entry2.get("cols_in_consensus_tree") or ()))
            label1 = entry1["name"] if entry1 else "Group 1"
            label2 = entry2["name"] if entry2 else "Group 2"

            mrca_subtree, mrca_marker, comp = _build_mrca_traces(highlight, layout)
            sister_traces = _clade_sister_overlay_traces(highlight, layout, connect=bool(sister_on))
            comp_traces = (
                _complement_overlay_traces(comp["tips1"], comp["tips2"], tips1, tips2)
                if complement_on else _complement_overlay_traces(set(), set(), tips1, tips2)
            )
            title_children = _tanglegram_title_children(label1, label2, highlight, in_1=in_1, in_2=in_2)
            clade_only_disabled = False

        dynamic = {
            _TANGLEGRAM_MRCA_SUBTREE: mrca_subtree,
            _TANGLEGRAM_HIGHLIGHT_LEFT: _highlight_overlay_trace(tips1, conn_tips, color=tip_color),
            _TANGLEGRAM_HIGHLIGHT_RIGHT: _highlight_overlay_trace(tips2, conn_tips, color=tip_color),
            _TANGLEGRAM_CONNECTORS: _connector_overlay_trace(tips1, tips2, conn_tips, color=conn_color),
            _TANGLEGRAM_MRCA_MARKER: mrca_marker,
            **sister_traces,
            **comp_traces,
        }
        if same_pair:
            return (
                _patch_traces(dynamic), no_update, title_children,
                clade_only_disabled, clade_only_disabled,
            )

        skel = layout["skeleton_traces"]
        all_traces = {0: skel[0], 1: skel[1], **dynamic}
        fig = go.Figure(data=[
            t if isinstance(t, (go.Scatter, go.Scattergl)) else go.Scattergl(**t)
            for t in (all_traces[i] for i in range(_TANGLEGRAM_N_TRACES))
        ])
        backbone = _backbone_color()
        fig.data[0].line.color = backbone
        fig.data[1].line.color = backbone
        fig.update_layout(
            template=get_template(),
            height=_tanglegram_height(px_per_tip, layout["max_y"]),
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(visible=False, range=[-0.05, right_start + 1.05]),
            yaxis=dict(visible=False),
            hovermode="closest",
            uirevision="clade-freq-tanglegram",
        )
        return fig, [uid1, uid2], title_children, clade_only_disabled, clade_only_disabled

    # ------ theme toggle → re-theme the Clade Exploration plots ------
    # Mirrors treespace's ``update_plot_theme``: rebuild with the active
    # template so backgrounds/axes follow light/dark. Beyond the template
    # we also flip the theme-sensitive trace colours that aren't
    # template-derived — the scatter's colour scale and the tanglegram's
    # backbone branches.
    @callback(
        Output("clade-freq-scatter", "figure", allow_duplicate=True),
        Input("plotly-template-store", "data"),
        State("clade-freq-scatter", "figure"),
        prevent_initial_call=True,
    )
    def retheme_clade_scatter(_template, current_fig):
        if not current_fig:
            return no_update
        fig = retheme_figure(current_fig, skip_invalid=True)
        # The clade-size scale isn't template-derived; swap it too. The
        # data trace (index 0) is the only one carrying a colour scale.
        if len(fig.data):
            try:
                fig.data[0].marker.colorscale = _scatter_colorscale()
            except (AttributeError, ValueError):
                pass
        return fig

    @callback(
        Output("clade-freq-tanglegram", "figure", allow_duplicate=True),
        Input("plotly-template-store", "data"),
        State("clade-freq-tanglegram", "figure"),
        prevent_initial_call=True,
    )
    def retheme_clade_tanglegram(_template, current_fig):
        if not current_fig or not current_fig.get("data"):
            return no_update
        fig = retheme_figure(current_fig, skip_invalid=True)
        backbone = _backbone_color()
        for idx in (0, 1):   # the two skeleton (backbone) branch traces
            if idx < len(fig.data):
                try:
                    fig.data[idx].line.color = backbone
                except (AttributeError, ValueError):
                    pass
        return fig

    @callback(
        Output("clade-freq-tanglegram", "figure", allow_duplicate=True),
        Input("tanglegram-yscale-slider", "value"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        prevent_initial_call=True,
    )
    def update_tanglegram_height(px_per_tip, uid1, uid2):
        """Slide-to-resize. The tanglegram's height scales with the
        number of tips × the slider value. Patches only
        ``layout.height`` so the 11-trace figure doesn't get rebuilt
        on every slider drag tick.

        No-ops when no consensus tree pair is selected yet (slider has nothing
        to resize against) or when the layout cache is cold (no
        click has rendered the tanglegram yet).
        """
        if not uid1 or not uid2:
            return no_update
        layout = _get_tanglegram_layout(uid1, uid2)
        if layout is None:
            return no_update
        patch = Patch()
        patch["layout"]["height"] = _tanglegram_height(
            px_per_tip, layout["max_y"]
        )
        return patch

    @callback(
        Output("clade-freq-tanglegram", "figure", allow_duplicate=True),
        Input("tanglegram-complement-toggle", "checked"),
        State("clade-freq-click-store", "data"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        State("clade-freq-tanglegram-pair-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_complement_highlights(checked, click_data, uid1, uid2, current_pair):
        """Show or hide the complementary-tip teal overlay without a new scatter click."""
        if (
            not click_data
            or click_data.get("kind") == "tip"
            or not uid1
            or not uid2
            or current_pair != [uid1, uid2]
        ):
            return no_update
        layout = _get_tanglegram_layout(uid1, uid2)
        if layout is None:
            return no_update
        if not checked:
            return _patch_traces({
                _TANGLEGRAM_COMPLEMENT_TIPS: None,
                _TANGLEGRAM_COMPLEMENT_CONN: None,
            })
        resolved = _resolved_clade(click_data, expected_pair=(uid1, uid2))
        if resolved is None:
            return no_update
        comp = _complement_tips_for_clade(set(resolved["tip_names"]), layout)
        return _patch_traces(
            _complement_overlay_traces(comp["tips1"], comp["tips2"], layout["tips1"], layout["tips2"])
        )

    @callback(
        Output("clade-freq-tanglegram", "figure", allow_duplicate=True),
        Input("tanglegram-sister-toggle", "checked"),
        State("clade-freq-click-store", "data"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        State("clade-freq-tanglegram-pair-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_sister_connectors(checked, click_data, uid1, uid2, current_pair):
        """Show or hide cross-tree G1/G2 sister connectors and landing tips."""
        if not click_data or not uid1 or not uid2 or current_pair != [uid1, uid2]:
            return no_update
        layout = _get_tanglegram_layout(uid1, uid2)
        if layout is None:
            return no_update

        if click_data.get("kind") == "tip":
            cached = state.get_clade_frequency_result(click_data.get("result_key"))
            taxon = str(click_data.get("taxon") or "")
            if cached is None or tuple(cached.get("pair", ())) != (uid1, uid2) or not taxon:
                return no_update
            sister_traces = _tip_sister_overlay_traces(taxon, layout, connect=bool(checked))
        else:
            resolved = _resolved_clade(click_data, expected_pair=(uid1, uid2))
            if resolved is None:
                return no_update
            sister_traces = _clade_sister_overlay_traces(
                set(resolved["tip_names"]), layout, connect=bool(checked)
            )
        return _patch_traces(sister_traces)

    @callback(
        Output("clade-freq-tanglegram", "figure", allow_duplicate=True),
        Input("tanglegram-clade-toggle", "checked"),
        State("clade-freq-click-store", "data"),
        State("clade-freq-consensus-tree-select-1", "value"),
        State("clade-freq-consensus-tree-select-2", "value"),
        State("clade-freq-tanglegram-pair-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_clade_connectors(checked, click_data, uid1, uid2, current_pair):
        """Show or hide blue cross-tree clade connectors without a new scatter click."""
        if (
            not click_data
            or click_data.get("kind") == "tip"
            or not uid1
            or not uid2
            or current_pair != [uid1, uid2]
        ):
            return no_update
        layout = _get_tanglegram_layout(uid1, uid2)
        if layout is None:
            return no_update
        if not checked:
            return _patch_traces({
                _TANGLEGRAM_HIGHLIGHT_LEFT: None,
                _TANGLEGRAM_HIGHLIGHT_RIGHT: None,
                _TANGLEGRAM_CONNECTORS: None,
            })
        resolved = _resolved_clade(click_data, expected_pair=(uid1, uid2))
        if resolved is None:
            return no_update
        tips1, tips2 = layout["tips1"], layout["tips2"]
        highlight = set(resolved["tip_names"])
        return _patch_traces({
            _TANGLEGRAM_HIGHLIGHT_LEFT: _highlight_overlay_trace(tips1, highlight, color=_MRCA_MARKER),
            _TANGLEGRAM_HIGHLIGHT_RIGHT: _highlight_overlay_trace(tips2, highlight, color=_MRCA_MARKER),
            _TANGLEGRAM_CONNECTORS: _connector_overlay_trace(tips1, tips2, highlight, color=_MRCA_CONN),
        })

    @callback(
        Output("export-clade-scatter-button", "disabled"),
        Input("clade-freq-result-key-store", "data"),
    )
    def toggle_clade_scatter_export_button(result_key):
        return not bool(result_key and state.get_clade_frequency_result(result_key))

    @callback(
        Output("export-clade-tanglegram-button", "disabled"),
        Input("clade-freq-tanglegram-pair-store", "data"),
    )
    def toggle_clade_tanglegram_export_button(pair):
        return not bool(pair)

    # ------ export SVG (same client-side path as treespace / within_run / diagnostics) ------
    clientside_callback(
        "function(n){return (n && window.ttExportSvg)"
        " ? window.ttExportSvg('clade-freq-scatter', 'clade_frequencies.svg')"
        " : window.dash_clientside.no_update;}",
        Output("notifications-container", "children", allow_duplicate=True),
        Input("export-clade-scatter-button", "n_clicks"),
        prevent_initial_call=True,
    )

    clientside_callback(
        "function(n){return (n && window.ttExportSvg)"
        " ? window.ttExportSvg('clade-freq-tanglegram', 'tanglegram.svg')"
        " : window.dash_clientside.no_update;}",
        Output("notifications-container", "children", allow_duplicate=True),
        Input("export-clade-tanglegram-button", "n_clicks"),
        prevent_initial_call=True,
    )
