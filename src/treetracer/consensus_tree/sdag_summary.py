"""Representation-agnostic integer-ID sDAG summary trees (MrHIPSTR / HIPSTR).

Operates directly on ``uint32`` clade column IDs and observed splits without
decoding clades into Python big-int bitsets:

- **Vectorized wavefront sDAG DP:** evaluates splits bottom-up in NumPy/SciPy
  waves using a linear-time reverse CSR (``coo_array.tocsr()``), a direct fast
  path for single-split parents, and zero-sort ``O(N)`` tie/dedup handling.
- **Two-hook adapter (`SdagCladeAdapter`):** decouples DP and serialization
  from clade storage (v3 bit-packed snapshots today, compact clade-ref tables
  next) by only asking for tip-column mapping and rare exact-tie keys.
- **Exact bitset-order parity in ``O(L)``:** for disjoint children ``(l, r)``,
  ``int_bitset(l) < int_bitset(r)`` iff ``max_leaf(l) < max_leaf(r)``, matching
  ``mrhipstr.py`` Newick/NEXUS output character-for-character without bitsets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
from scipy.sparse import coo_array

from ..rf.rooted_facts import RootedFactsSnapshot
from .mrhipstr import (
    MAJORITY_RULE_REWARD,
    NEGATIVE_BRANCH_TOLERANCE,
    _format_finite_float,
    _format_nexus_token,
    _new_nexus_preamble,
    _normalise_snapshot_taxon_name,
    _quote_nexus_label,
)
from .rooted_facts import (
    _COUNT_CHUNK_ROWS,
    _normalise_chunk_rows,
    _normalise_selected_rows,
)


_MAX_CHUNK_ENTRIES = 8 << 20  # cap per-chunk node buffer near 64 MB

# Lowest set bit (0..7) per uint8 byte under RapidTrees' little-bit-order packing.
_LOWEST_BIT = np.array(
    [0 if v == 0 else (v & -v).bit_length() - 1 for v in range(256)],
    dtype=np.int32,
)


@dataclass(frozen=True, slots=True)
class SdagCladeAdapter:
    """Two-hook clade-representation adapter for sDAG MrHIPSTR.

    - ``tip_taxon_by_col(tip_cols)`` maps singleton tip column IDs to taxon
      indices ``0..n_taxa-1``.
    - ``split_tie_key(left_col, right_col)`` returns a canonical key matching
      ``mrhipstr.py``'s bitset order (only invoked on exact float64 DP ties).
    """

    tip_taxon_by_col: Callable[[np.ndarray], dict[int, int]]
    split_tie_key: Callable[[int, int], Any]


def _packed_clades_adapter(
    packed_clades: np.ndarray,
    n_taxa: int,
) -> SdagCladeAdapter:
    """Build an :class:`SdagCladeAdapter` for v3 bit-packed ``packed_clades``."""

    def _tip_taxon_by_col(tip_cols: np.ndarray) -> dict[int, int]:
        if len(tip_cols) != n_taxa:
            raise ValueError("rooted facts are missing active singleton tip clades")
        sub = packed_clades[tip_cols]
        if not np.all(np.bitwise_count(sub).sum(axis=1) == 1):
            raise ValueError("rooted facts tip columns are not valid singletons")
        fb = np.argmax(sub != 0, axis=1)
        taxa = (8 * fb + _LOWEST_BIT[sub[np.arange(n_taxa), fb]]).tolist()
        if len(set(taxa)) != n_taxa or min(taxa) < 0 or max(taxa) >= n_taxa:
            raise ValueError("rooted facts singleton tips do not cover all taxa")
        return {int(col): int(t) for col, t in zip(tip_cols.tolist(), taxa)}

    def _split_tie_key(left_col: int, right_col: int) -> tuple[int, int]:
        l_bits = int.from_bytes(packed_clades[left_col].tobytes(), "little")
        r_bits = int.from_bytes(packed_clades[right_col].tobytes(), "little")
        return (l_bits, r_bits) if l_bits < r_bits else (r_bits, l_bits)

    return SdagCladeAdapter(_tip_taxon_by_col, _split_tie_key)


def _resolve_adapter(facts: object, adapter: SdagCladeAdapter | None) -> SdagCladeAdapter:
    if adapter is not None:
        return adapter
    if isinstance(facts, RootedFactsSnapshot):
        return _packed_clades_adapter(facts.packed_clades, facts.n_taxa)
    raise TypeError("facts must be a RootedFactsSnapshot or paired with an SdagCladeAdapter")


@dataclass(frozen=True, slots=True)
class SdagSelectionSummary:
    """Sufficient statistics aggregated over one selection of rooted facts."""

    n_trees: int
    n_taxa: int
    n_clades: int
    root_column: int
    leaf_names: tuple[str, ...]
    counts: np.ndarray                # int64[n_clades]
    height_sums: np.ndarray           # float64[n_clades]
    root_height_sum: float
    active_splits: np.ndarray         # uint32[n_active_splits, 3] (parent, lo, hi)
    tip_taxon_by_col: dict[int, int]  # singleton column ID -> taxon index 0..n_taxa-1


@dataclass(frozen=True, slots=True)
class SdagHipstrTopology:
    """Selected HIPSTR / MrHIPSTR topology represented purely by column IDs."""

    root_column: int
    n_taxa: int
    selected_columns: tuple[int, ...]
    selected_splits: dict[int, tuple[int, int]]
    cols_in_consensus_tree: frozenset[int]
    objective_score: float
    log_clade_credibility: float
    majority_clade_count: int
    majority_rule: bool


@dataclass(frozen=True, slots=True)
class SdagMrHipstrTree:
    """Mean-height sDAG MrHIPSTR tree and its serialized NEXUS document."""

    topology: SdagHipstrTopology
    mean_heights: dict[int, float]
    clade_frequencies: dict[int, float]
    branch_lengths: dict[int, float]
    newick: str
    tree_line: str
    nexus_bytes: bytes
    negative_branch_count: int
    minimum_branch_length: float | None


def _mark_dedup(ids: np.ndarray, buf: np.ndarray) -> np.ndarray:
    """Deduplicate ``ids`` in O(len(ids)) without sorting by marking zeroed slots."""
    mark = -1 - np.arange(len(ids), dtype=np.int32)
    buf[ids] = mark
    return ids[buf[ids] == mark]


def aggregate_sdag_selection(
    facts: Any,
    selected_rows: Sequence[int] | np.ndarray,
    *,
    adapter: SdagCladeAdapter | None = None,
    chunk_rows: int = _COUNT_CHUNK_ROWS,
    progress: Callable[[float], None] | None = None,
) -> SdagSelectionSummary:
    """Aggregate clade counts, height sums, and active splits over ``selected_rows``."""
    resolved = _resolve_adapter(facts, adapter)
    rows = _normalise_selected_rows(selected_rows, n_trees=facts.n_trees)
    step = min(
        _normalise_chunk_rows(chunk_rows),
        max(1, _MAX_CHUNK_ENTRIES // max(1, facts.nodes_per_tree)),
    )

    n_clades, n_taxa, n_splits = facts.n_clades, facts.n_taxa, facts.n_observed_splits
    if facts.root_column != n_clades:
        raise ValueError("rooted-facts root sentinel does not equal n_clades")

    counts = np.zeros(n_clades, dtype=np.int64)
    height_sums = np.zeros(n_clades, dtype=np.float64)
    split_mask = np.zeros(n_splits, dtype=np.bool_)

    for start in range(0, rows.size, step):
        if progress is not None:
            progress(start / rows.size)
        block = rows[start : start + step]
        columns = facts.clade_columns[block]
        heights = facts.node_heights[block]
        if np.any(columns >= n_clades):
            raise ValueError("rooted-facts clade row references an invalid column")
        if not np.all(np.isfinite(heights)):
            raise ValueError("rooted-facts node heights contain a non-finite value")
        flat_cols = columns.reshape(-1).astype(np.intp, copy=False)
        counts += np.bincount(flat_cols, minlength=n_clades)
        height_sums += np.bincount(
            flat_cols, weights=heights.reshape(-1), minlength=n_clades
        )
        sids = facts.split_ids[block]
        if np.any(sids >= n_splits):
            raise ValueError("rooted-facts row references an invalid split ID")
        split_mask[sids.reshape(-1)] = True

    if not np.all(np.isfinite(height_sums)):
        raise ValueError("rooted-facts clade height sums are non-finite")

    rhs = facts.root_heights[rows].astype(np.float64)
    if not np.all(np.isfinite(rhs)):
        raise ValueError("rooted-facts root heights contain a non-finite value")
    # Preserve left-to-right caller order so float64 summation matches mrhipstr.py.
    root_height_sum = sum(rhs.tolist(), 0.0)
    if not math.isfinite(root_height_sum):
        raise ValueError("rooted-facts root height sum is non-finite")

    leaf_names = tuple(_normalise_snapshot_taxon_name(n) for n in facts.leaf_names)
    if any(not n for n in leaf_names):
        raise ValueError("rooted-facts leaf names contain an empty taxon name")
    if len(set(leaf_names)) != len(leaf_names):
        raise ValueError("rooted-facts leaf names contain duplicate normalized names")

    active_splits = facts.split_table[np.flatnonzero(split_mask)]

    # Singleton tips appear in every selected tree and never appear as split parents.
    is_parent = np.zeros(n_clades + 1, dtype=np.bool_)
    if len(active_splits):
        is_parent[active_splits[:, 0]] = True
    tip_cols = np.flatnonzero((counts == rows.size) & (~is_parent[:n_clades]))
    tip_taxon_by_col = resolved.tip_taxon_by_col(tip_cols)

    counts.setflags(write=False)
    height_sums.setflags(write=False)
    return SdagSelectionSummary(
        n_trees=int(rows.size),
        n_taxa=n_taxa,
        n_clades=n_clades,
        root_column=facts.root_column,
        leaf_names=leaf_names,
        counts=counts,
        height_sums=height_sums,
        root_height_sum=root_height_sum,
        active_splits=active_splits,
        tip_taxon_by_col=tip_taxon_by_col,
    )


def compute_sdag_hipstr_topology(
    *,
    facts: Any,
    summary: SdagSelectionSummary,
    majority_rule: bool = True,
    adapter: SdagCladeAdapter | None = None,
    progress: Callable[[float], None] | None = None,
) -> SdagHipstrTopology:
    """Select the exact MrHIPSTR / HIPSTR topology via vectorized wavefront DP."""
    if not isinstance(majority_rule, bool):
        raise TypeError("majority_rule must be a bool")
    tie_key_fn = _resolve_adapter(facts, adapter).split_tie_key

    n_taxa, n_clades, root_col = summary.n_taxa, summary.n_clades, summary.root_column
    n_nodes = n_clades + 1
    tip_taxon_by_col = summary.tip_taxon_by_col
    act_splits = summary.active_splits
    n_act_splits = len(act_splits)
    if n_act_splits == 0:
        raise ValueError("active rooted-facts selection contains no observed splits")

    parents = act_splits[:, 0].astype(np.intp, copy=False)
    lefts = act_splits[:, 1].astype(np.intp, copy=False)
    rights = act_splits[:, 2].astype(np.intp, copy=False)

    is_tip = np.zeros(n_nodes, dtype=np.bool_)
    is_tip[list(tip_taxon_by_col)] = True

    frequencies = np.zeros(n_nodes, dtype=np.float64)
    frequencies[:n_clades] = summary.counts.astype(np.float64) / float(summary.n_trees)
    frequencies[root_col] = 1.0

    node_bonus = np.zeros(n_nodes, dtype=np.float64)
    active_internal = np.flatnonzero((summary.counts > 0) & (~is_tip[:n_clades]))
    if len(active_internal):
        f_int = frequencies[active_internal]
        node_bonus[active_internal] = np.log(f_int)
        if majority_rule:
            node_bonus[active_internal] += np.where(f_int > 0.5, MAJORITY_RULE_REWARD, 0.0)
    if majority_rule:
        node_bonus[root_col] = MAJORITY_RULE_REWARD

    # Reverse CSR (internal child -> dependent splits) via SciPy's O(N) counting sort.
    idx_dtype = (
        np.int32 if n_clades < 0x7FFF_FFFF and n_act_splits < 0x7FFF_FFFF else np.intp
    )
    s_idx = np.arange(n_act_splits, dtype=idx_dtype)
    l_int, r_int = ~is_tip[lefts], ~is_tip[rights]
    dep_child = np.concatenate(
        [lefts[l_int].astype(idx_dtype, copy=False), rights[r_int].astype(idx_dtype, copy=False)]
    )
    dep_split = np.concatenate([s_idx[l_int], s_idx[r_int]])
    if len(dep_child):
        csr = coo_array(
            (np.empty(len(dep_child), dtype=np.int8), (dep_child, dep_split)),
            shape=(n_clades, n_act_splits),
        ).tocsr()
        dep_offsets, dep_splits_by_child = csr.indptr, csr.indices
    else:
        dep_offsets = np.zeros(n_clades + 1, dtype=idx_dtype)
        dep_splits_by_child = np.empty(0, dtype=idx_dtype)

    scores = np.full(n_nodes, -np.inf, dtype=np.float64)
    scores[is_tip] = 0.0
    best_sub = np.full(n_nodes, -np.inf, dtype=np.float64)
    best_split_idx = np.full(n_nodes, -1, dtype=idx_dtype)

    remaining_splits = np.bincount(parents, minlength=n_nodes).astype(np.int32)
    is_single_parent = remaining_splits == 1
    split_unready = l_int.astype(np.int32) + r_int.astype(np.int32)
    ready_splits = np.flatnonzero(split_unready == 0).astype(idx_dtype)

    processed_splits = 0
    while len(ready_splits):
        if progress is not None:
            progress(processed_splits / n_act_splits)
        processed_splits += len(ready_splits)

        ps = parents[ready_splits]
        cand = scores[lefts[ready_splits]] + scores[rights[ready_splits]]

        # Fast path: single-split parents (~85% of splits) cannot compete or tie.
        single_mask = is_single_parent[ps]
        if bool(np.all(single_mask)):
            best_split_idx[ps] = ready_splits
            scores[ps] = node_bonus[ps] + cand
            done_p = ps
        else:
            p_single = ps[single_mask]
            if len(p_single):
                best_split_idx[p_single] = ready_splits[single_mask]
                scores[p_single] = node_bonus[p_single] + cand[single_mask]

            multi_mask = ~single_mask
            pm, sm, cm = ps[multi_mask], ready_splits[multi_mask], cand[multi_mask]
            better_or_tie = cm >= best_sub[pm]
            if np.any(better_or_tie):
                p_bt, s_bt, c_bt = pm[better_or_tie], sm[better_or_tie], cm[better_or_tie]
                old_best, old_idx = best_sub[p_bt].copy(), best_split_idx[p_bt].copy()
                np.maximum.at(best_sub, p_bt, c_bt)
                win = c_bt == best_sub[p_bt]
                p_w, s_w = p_bt[win], s_bt[win]
                old_b_w, old_i_w = old_best[win], old_idx[win]

                # Direct scatter exposes duplicate-parent ties in O(|p_w|) with zero sort.
                best_split_idx[p_w] = s_w
                in_wave_tie = best_split_idx[p_w] != s_w
                cross_ties = (old_i_w >= 0) & (best_sub[p_w] == old_b_w)
                if np.any(in_wave_tie) or np.any(cross_ties):
                    tied_mask = np.isin(p_w, np.unique(p_w[in_wave_tie | cross_ties]))
                    groups: dict[int, list[int]] = {}
                    for tp_i, ts_i, oi_i, ob_i in zip(
                        p_w[tied_mask].tolist(),
                        s_w[tied_mask].tolist(),
                        old_i_w[tied_mask].tolist(),
                        old_b_w[tied_mask].tolist(),
                    ):
                        cands = groups.setdefault(tp_i, [])
                        cands.append(ts_i)
                        if oi_i >= 0 and ob_i == float(best_sub[tp_i]) and oi_i not in cands:
                            cands.append(oi_i)
                    for tp_i, cands in groups.items():
                        best_split_idx[tp_i] = min(
                            cands, key=lambda sid: tie_key_fn(int(lefts[sid]), int(rights[sid]))
                        )

            np.subtract.at(remaining_splits, pm, 1)
            zero_pm = pm[remaining_splits[pm] == 0]
            if len(zero_pm):
                done_multi = _mark_dedup(zero_pm, remaining_splits)
                scores[done_multi] = node_bonus[done_multi] + best_sub[done_multi]
                done_p = np.concatenate([p_single, done_multi]) if len(p_single) else done_multi
            else:
                done_p = p_single

        notify = done_p[done_p < n_clades]
        if not len(notify):
            break

        starts = dep_offsets[notify].astype(np.intp, copy=False)
        lens = (dep_offsets[notify + 1] - dep_offsets[notify]).astype(np.intp, copy=False)
        nz = lens > 0
        if not np.any(nz):
            break
        starts, lens = starts[nz], lens[nz]
        group_starts = np.empty(len(lens), dtype=np.intp)
        group_starts[0] = 0
        if len(lens) > 1:
            np.cumsum(lens[:-1], out=group_starts[1:])
        touched = dep_splits_by_child[
            np.arange(int(lens.sum()), dtype=np.intp) + np.repeat(starts - group_starts, lens)
        ]

        np.subtract.at(split_unready, touched, 1)
        cand_ready = touched[split_unready[touched] == 0]
        ready_splits = (
            _mark_dedup(cand_ready, split_unready).astype(idx_dtype, copy=False)
            if len(cand_ready)
            else np.empty(0, dtype=idx_dtype)
        )

    if processed_splits != n_act_splits or not math.isfinite(float(scores[root_col])):
        raise ValueError("sDAG DP did not reach a finite score for the root")

    # Single-pass postorder backtrack (2L - 1 nodes) from root_col.
    postorder: list[int] = []
    selected_set: set[int] = set()
    raw_splits: dict[int, tuple[int, int]] = {}
    stack: list[tuple[int, bool]] = [(root_col, False)]
    while stack:
        col, expanded = stack.pop()
        if expanded:
            postorder.append(col)
            continue
        if col in selected_set:
            raise ValueError(f"backtracking visited clade column {col} twice")
        selected_set.add(col)
        if col in tip_taxon_by_col:
            postorder.append(col)
            continue
        sid = int(best_split_idx[col])
        if sid < 0:
            raise ValueError(f"selected internal column {col} has no backpointer")
        l_col, r_col = int(lefts[sid]), int(rights[sid])
        raw_splits[col] = (l_col, r_col)
        stack.extend(((col, True), (r_col, False), (l_col, False)))

    if len(selected_set) != 2 * n_taxa - 1 or len(raw_splits) != n_taxa - 1:
        raise ValueError("selected sDAG topology is not a binary tree")

    # For disjoint clades, int_bitset(l) < int_bitset(r) iff max_leaf(l) < max_leaf(r).
    max_leaf: dict[int, int] = {}
    sub_size: dict[int, int] = {}
    selected_splits: dict[int, tuple[int, int]] = {}
    for col in postorder:
        if col in tip_taxon_by_col:
            max_leaf[col] = tip_taxon_by_col[col]
            sub_size[col] = 1
        else:
            l_col, r_col = raw_splits[col]
            if max_leaf[l_col] > max_leaf[r_col]:
                l_col, r_col = r_col, l_col
            selected_splits[col] = (l_col, r_col)
            max_leaf[col] = max_leaf[r_col]
            sub_size[col] = sub_size[l_col] + sub_size[r_col]

    # (sub_size, max_leaf) is unique per clade in a binary tree and matches bitset order.
    selected_columns = tuple(sorted(selected_set, key=lambda c: (sub_size[c], max_leaf[c])))
    log_clade_credibility = math.fsum(
        math.log(float(frequencies[c])) for c in selected_columns if c not in tip_taxon_by_col
    )
    majority_clade_count = sum(
        1
        for c in selected_columns
        if c not in tip_taxon_by_col and c != root_col and float(frequencies[c]) > 0.5
    )

    return SdagHipstrTopology(
        root_column=root_col,
        n_taxa=n_taxa,
        selected_columns=selected_columns,
        selected_splits=selected_splits,
        cols_in_consensus_tree=frozenset(c for c in selected_columns if c != root_col),
        objective_score=float(scores[root_col]),
        log_clade_credibility=log_clade_credibility,
        majority_clade_count=majority_clade_count,
        majority_rule=majority_rule,
    )


def _resolve_tip_labels_by_index(
    leaf_names: tuple[str, ...],
    canonical_translate: Mapping[object, object] | None,
) -> tuple[list[str], tuple[tuple[str, str], ...]]:
    if canonical_translate is not None and not isinstance(canonical_translate, Mapping):
        raise TypeError("canonical_translate must be a mapping or None")
    if not canonical_translate:
        return [_quote_nexus_label(t) for t in leaf_names], ()

    token_by_taxon: dict[str, str] = {}
    seen_tokens: set[str] = set()
    for raw_token, raw_taxon in canonical_translate.items():
        token = _normalise_snapshot_taxon_name(raw_token)
        taxon = _normalise_snapshot_taxon_name(raw_taxon)
        if not token or token in seen_tokens:
            raise ValueError("canonical Translate map contains an empty or duplicate token")
        if taxon in token_by_taxon:
            raise ValueError(f"canonical Translate map assigns multiple tokens to taxon {taxon!r}")
        seen_tokens.add(token)
        token_by_taxon[taxon] = token
    if set(token_by_taxon) != set(leaf_names):
        raise ValueError("canonical Translate map does not match leaf_names")

    entries = tuple((token_by_taxon[t], t) for t in leaf_names)
    if all(token == taxon for token, taxon in entries):
        entries = ()
    return [_format_nexus_token(token_by_taxon[t]) for t in leaf_names], entries


def serialize_sdag_mrhipstr_tree(
    *,
    topology: SdagHipstrTopology,
    summary: SdagSelectionSummary,
    canonical_translate: Mapping[object, object] | None = None,
    nexus_preamble: bytes | None = None,
    tree_name: str = "MrHIPSTR",
) -> SdagMrHipstrTree:
    """Apply exact-clade mean heights and serialize an sDAG MrHIPSTR NEXUS tree."""
    if not topology.majority_rule:
        raise ValueError("mean-height MrHIPSTR export requires majority_rule=True")
    if not isinstance(tree_name, str):
        raise TypeError("tree_name must be a string")
    formatted_tree_name = _format_nexus_token(tree_name)
    tip_labels, translate_entries = _resolve_tip_labels_by_index(
        summary.leaf_names, canonical_translate
    )

    root_col = topology.root_column
    tip_taxon_by_col = summary.tip_taxon_by_col
    parent_by_col: dict[int, int] = {}
    for p_col, (l_col, r_col) in topology.selected_splits.items():
        parent_by_col[l_col] = p_col
        parent_by_col[r_col] = p_col

    mean_heights: dict[int, float] = {}
    clade_frequencies: dict[int, float] = {}
    for col in topology.selected_columns:
        obs_count = summary.n_trees if col == root_col else int(summary.counts[col])
        h_sum = summary.root_height_sum if col == root_col else float(summary.height_sums[col])
        if obs_count <= 0:
            raise ValueError(f"selected column {col} has no observations")
        mean_h = h_sum / obs_count
        if not math.isfinite(mean_h):
            raise ValueError(f"selected column {col} has non-finite mean height")
        mean_heights[col] = mean_h
        clade_frequencies[col] = obs_count / summary.n_trees

    branch_lengths: dict[int, float] = {}
    negative_branch_count = 0
    for col in topology.selected_columns:
        if col == root_col:
            continue
        bl = mean_heights[parent_by_col[col]] - mean_heights[col]
        if not math.isfinite(bl):
            raise ValueError(f"edge to column {col} has non-finite length")
        if -NEGATIVE_BRANCH_TOLERANCE <= bl < 0.0:
            bl = 0.0
        elif bl < -NEGATIVE_BRANCH_TOLERANCE:
            negative_branch_count += 1
        branch_lengths[col] = bl

    def node_suffix(col: int) -> str:
        ann = [] if col in tip_taxon_by_col else [
            "posterior=" + _format_finite_float(clade_frequencies[col])
        ]
        ann.append("height_mean=" + _format_finite_float(mean_heights[col]))
        suffix = "[&" + ",".join(ann) + "]"
        return suffix if col == root_col else suffix + ":" + _format_finite_float(branch_lengths[col])

    parts: list[str] = []
    emit_stack: list[tuple[str, int | str]] = [("node", root_col)]
    while emit_stack:
        action, value = emit_stack.pop()
        if action == "text":
            parts.append(str(value))
            continue
        col = int(value)
        taxon_idx = tip_taxon_by_col.get(col)
        if taxon_idx is not None:
            parts.append(tip_labels[taxon_idx] + node_suffix(col))
            continue
        l_col, r_col = topology.selected_splits[col]
        parts.append("(")
        emit_stack.extend(
            (("text", node_suffix(col)), ("text", ")"), ("node", r_col), ("text", ","), ("node", l_col))
        )

    newick = "".join(parts) + ";"
    tree_metadata = ",".join((
        "lnCladeCred=" + _format_finite_float(topology.log_clade_credibility),
        "summaryMethod=MrHIPSTR",
        "heightMethod=mean",
        f"majorityClades={topology.majority_clade_count}",
        f"negativeBranches={negative_branch_count}",
    ))
    tree_line = f"tree {formatted_tree_name} [&{tree_metadata}] = [&R] {newick}"

    if nexus_preamble is None:
        preamble = _new_nexus_preamble(translate_entries)
    else:
        if not isinstance(nexus_preamble, bytes):
            raise TypeError("nexus_preamble must be bytes or None")
        if not re.search(rb"(?i)\bbegin\s+trees\s*;", nexus_preamble):
            raise ValueError("nexus_preamble has no open Begin trees block")
        if nexus_preamble.rstrip().lower().endswith(b"end;"):
            raise ValueError("nexus_preamble already closes its final block")
        preamble = nexus_preamble if nexus_preamble.endswith(b"\n") else nexus_preamble + b"\n"
    nexus_bytes = preamble + tree_line.encode("utf-8") + b"\nEnd;\n"

    return SdagMrHipstrTree(
        topology=topology,
        mean_heights=mean_heights,
        clade_frequencies=clade_frequencies,
        branch_lengths=branch_lengths,
        newick=newick,
        tree_line=tree_line,
        nexus_bytes=nexus_bytes,
        negative_branch_count=negative_branch_count,
        minimum_branch_length=min(branch_lengths.values()) if branch_lengths else None,
    )


def summarize_sdag_mrhipstr(
    facts: Any,
    selected_rows: Sequence[int] | np.ndarray,
    *,
    adapter: SdagCladeAdapter | None = None,
    canonical_translate: Mapping[object, object] | None = None,
    nexus_preamble: bytes | None = None,
    tree_name: str = "MrHIPSTR",
    chunk_rows: int = _COUNT_CHUNK_ROWS,
) -> SdagMrHipstrTree:
    """End-to-end integer-ID sDAG MrHIPSTR summary from rooted facts."""
    resolved = _resolve_adapter(facts, adapter)
    summary = aggregate_sdag_selection(
        facts, selected_rows, adapter=resolved, chunk_rows=chunk_rows
    )
    topology = compute_sdag_hipstr_topology(
        facts=facts, summary=summary, majority_rule=True, adapter=resolved
    )
    return serialize_sdag_mrhipstr_tree(
        topology=topology,
        summary=summary,
        canonical_translate=canonical_translate,
        nexus_preamble=nexus_preamble,
        tree_name=tree_name,
    )
