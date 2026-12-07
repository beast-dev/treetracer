"""Representation-agnostic integer-ID sDAG summary trees (MrHIPSTR / HIPSTR).

This standalone module mirrors :mod:`~treetracer.consensus_tree.mrhipstr` and
:mod:`~treetracer.consensus_tree.rooted_facts` without modifying them, so both
the legacy big-int bitset path and the vectorized sDAG path can coexist for
parity checks and benchmarking.

Key scalability properties:
- **Zero big-int bitset decoding:** all DP states, observed splits, and heights
  are indexed by ``uint32`` column IDs rather than decoding every clade into a
  Python arbitrary-precision integer.
- **Vectorized wavefront sDAG DP:** evaluates splits in topological waves over
  flat NumPy/SciPy CSR arrays instead of an ``O(C)`` Python dict loop.
- **Representation-agnostic adapter:** any rooted-facts representation (v3
  bit-packed :class:`~treetracer.rf.rooted_facts.RootedFactsSnapshot` today, or
  future compact clade-ref snapshots) only supplies a two-hook
  :class:`SdagCladeAdapter` for mapping the ``n_taxa`` tip columns and breaking
  rare exact float64 DP ties.
- **Exact bitset-order parity in ``O(L)``:** for disjoint children ``(l, r)``,
  ``int_bitset(l) < int_bitset(r)`` iff ``max_leaf(l) < max_leaf(r)``, so
  winning-tree child ordering and Newick serialization match ``mrhipstr.py``
  character-for-character without ever materializing bitsets.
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
    MrHipstrTree,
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


# ---------------------------------------------------------------------------
# Representation adapter & pure integer-ID data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SdagCladeAdapter:
    """Two-hook clade-representation adapter for sDAG MrHIPSTR.

    - ``tip_taxon_by_col(tip_cols)`` validates and maps the ``n_taxa``
      singleton tip column IDs to taxon indices ``0..n_taxa-1``.
    - ``split_tie_key(left_col, right_col)`` returns a canonical comparable key
      matching ``mrhipstr.py``'s bitset order (only invoked on exact float64
      DP objective ties).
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
        l_bits = int.from_bytes(packed_clades[left_col].tobytes(), byteorder="little")
        r_bits = int.from_bytes(packed_clades[right_col].tobytes(), byteorder="little")
        return (l_bits, r_bits) if l_bits < r_bits else (r_bits, l_bits)

    return SdagCladeAdapter(
        tip_taxon_by_col=_tip_taxon_by_col,
        split_tie_key=_split_tie_key,
    )


def _resolve_adapter(
    facts: object,
    adapter: SdagCladeAdapter | None,
) -> SdagCladeAdapter:
    if adapter is not None:
        return adapter
    if isinstance(facts, RootedFactsSnapshot):
        return _packed_clades_adapter(facts.packed_clades, facts.n_taxa)
    raise TypeError(
        "facts must be a RootedFactsSnapshot or be paired with an SdagCladeAdapter"
    )


@dataclass(frozen=True, slots=True)
class SdagSelectionSummary:
    """Sufficient statistics aggregated over one selection of rooted facts."""

    n_trees: int
    n_taxa: int
    n_clades: int
    root_column: int
    leaf_names: tuple[str, ...]
    counts: np.ndarray              # int64[n_clades]
    height_sums: np.ndarray         # float64[n_clades]
    root_height_sum: float
    active_splits: np.ndarray       # uint32[n_active_splits, 3] (parent, lo, hi)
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


# ---------------------------------------------------------------------------
# Selection aggregation
# ---------------------------------------------------------------------------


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

    n_clades = facts.n_clades
    n_taxa = facts.n_taxa
    n_observed_splits = facts.n_observed_splits
    if facts.root_column != n_clades:
        raise ValueError("rooted-facts root sentinel does not equal n_clades")

    counts = np.zeros(n_clades, dtype=np.int64)
    height_sums = np.zeros(n_clades, dtype=np.float64)
    observed_split_mask = np.zeros(n_observed_splits, dtype=np.bool_)

    for start in range(0, rows.size, step):
        if progress is not None:
            progress(start / rows.size)
        row_block = rows[start : start + step]
        columns = facts.clade_columns[row_block]
        heights = facts.node_heights[row_block]
        if np.any(columns >= n_clades):
            raise ValueError("rooted-facts clade row references an invalid column")
        if not np.all(np.isfinite(heights)):
            raise ValueError("rooted-facts node heights contain a non-finite value")
        flat_cols = columns.reshape(-1).astype(np.intp, copy=False)
        counts += np.bincount(flat_cols, minlength=n_clades)
        height_sums += np.bincount(
            flat_cols,
            weights=heights.reshape(-1),
            minlength=n_clades,
        )

        sids = facts.split_ids[row_block]
        if np.any(sids >= n_observed_splits):
            raise ValueError("rooted-facts row references an invalid split ID")
        observed_split_mask[sids.reshape(-1)] = True

    if not np.all(np.isfinite(height_sums)):
        raise ValueError("rooted-facts clade height sums are non-finite")

    root_height_sum = 0.0
    for row in rows.tolist():
        rh = float(facts.root_heights[row])
        if not math.isfinite(rh):
            raise ValueError("rooted-facts root heights contain a non-finite value")
        root_height_sum += rh
    if not math.isfinite(root_height_sum):
        raise ValueError("rooted-facts root height sum is non-finite")

    leaf_names = tuple(
        _normalise_snapshot_taxon_name(name) for name in facts.leaf_names
    )
    if any(not name for name in leaf_names):
        raise ValueError("rooted-facts leaf names contain an empty taxon name")
    if len(set(leaf_names)) != len(leaf_names):
        raise ValueError("rooted-facts leaf names contain duplicate normalized names")

    active_splits = facts.split_table[np.flatnonzero(observed_split_mask)]

    # Identify singleton tip columns in O(C) without scanning the clade catalog:
    # tips appear in every tree and never appear as parents in active_splits.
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


# ---------------------------------------------------------------------------
# Vectorized wavefront sDAG HIPSTR / MrHIPSTR DP
# ---------------------------------------------------------------------------


def compute_sdag_hipstr_topology(
    *,
    facts: Any,
    summary: SdagSelectionSummary,
    majority_rule: bool,
    adapter: SdagCladeAdapter | None = None,
    progress: Callable[[float], None] | None = None,
) -> SdagHipstrTopology:
    """Select the exact HIPSTR / MrHIPSTR topology via vectorized sDAG wavefront DP."""
    if not isinstance(majority_rule, bool):
        raise TypeError("majority_rule must be a bool")
    resolved = _resolve_adapter(facts, adapter)

    n_taxa = summary.n_taxa
    n_clades = summary.n_clades
    root_col = summary.root_column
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

    # Precompute clade frequencies and intrinsic node scores in float64.
    n_trees_f = float(summary.n_trees)
    frequencies = np.zeros(n_nodes, dtype=np.float64)
    frequencies[:n_clades] = summary.counts.astype(np.float64) / n_trees_f
    frequencies[root_col] = 1.0

    node_bonus = np.zeros(n_nodes, dtype=np.float64)
    active_internal = np.flatnonzero((summary.counts > 0) & (~is_tip[:n_clades]))
    if len(active_internal):
        f_int = frequencies[active_internal]
        node_bonus[active_internal] = np.log(f_int)
        if majority_rule:
            node_bonus[active_internal] += np.where(
                f_int > 0.5, MAJORITY_RULE_REWARD, 0.0
            )
    # Match mrhipstr.py: root has freq = 1.0 -> log(1.0) = 0.0 plus majority bonus.
    if majority_rule:
        node_bonus[root_col] = MAJORITY_RULE_REWARD

    # Build reverse CSR mapping internal child -> dependent active split indices
    # via SciPy's O(N) C++ counting-sort ``coo_array.tocsr()`` (no O(N log N) argsort).
    idx_dtype = (
        np.int32
        if n_clades < 0x7FFF_FFFF and n_act_splits < 0x7FFF_FFFF
        else np.intp
    )
    s_idx = np.arange(n_act_splits, dtype=idx_dtype)
    l_int = ~is_tip[lefts]
    r_int = ~is_tip[rights]
    dep_child = np.concatenate(
        [
            lefts[l_int].astype(idx_dtype, copy=False),
            rights[r_int].astype(idx_dtype, copy=False),
        ]
    )
    dep_split = np.concatenate([s_idx[l_int], s_idx[r_int]])
    if len(dep_child):
        csr = coo_array(
            (np.empty(len(dep_child), dtype=np.int8), (dep_child, dep_split)),
            shape=(n_clades, n_act_splits),
        ).tocsr()
        dep_offsets = csr.indptr
        dep_splits_by_child = csr.indices
    else:
        dep_offsets = np.zeros(n_clades + 1, dtype=idx_dtype)
        dep_splits_by_child = np.empty(0, dtype=idx_dtype)

    # Wavefront DP state.
    scores = np.full(n_nodes, -np.inf, dtype=np.float64)
    scores[is_tip] = 0.0
    best_sub = np.full(n_nodes, -np.inf, dtype=np.float64)
    best_split_idx = np.full(n_nodes, -1, dtype=idx_dtype)

    remaining_splits = np.bincount(parents, minlength=n_nodes).astype(np.int32)
    is_single_parent = remaining_splits == 1
    split_unready = l_int.astype(np.int32) + r_int.astype(np.int32)
    ready_splits = np.flatnonzero(split_unready == 0).astype(idx_dtype)

    processed_splits = 0
    tie_key_fn = resolved.split_tie_key

    while len(ready_splits):
        if progress is not None:
            progress(processed_splits / n_act_splits)
        processed_splits += len(ready_splits)

        ps = parents[ready_splits]
        cand = scores[lefts[ready_splits]] + scores[rights[ready_splits]]

        # Fast path: single-split parents (typically ~85% of all sDAG splits)
        # cannot compete or tie, skipping maximum.at, subtract.at, and dedup.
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
            pm = ps[multi_mask]
            sm = ready_splits[multi_mask]
            cm = cand[multi_mask]

            better_or_tie = cm >= best_sub[pm]
            if np.any(better_or_tie):
                p_bt = pm[better_or_tie]
                s_bt = sm[better_or_tie]
                c_bt = cm[better_or_tie]

                old_best = best_sub[p_bt].copy()
                old_idx = best_split_idx[p_bt].copy()

                np.maximum.at(best_sub, p_bt, c_bt)
                win = c_bt == best_sub[p_bt]
                p_w = p_bt[win]
                s_w = s_bt[win]
                old_b_w = old_best[win]
                old_i_w = old_idx[win]

                # Write winners; detect duplicate-parent ties in O(|p_w|) with
                # zero sorting (an overwritten write leaves best_split_idx != s_w).
                best_split_idx[p_w] = s_w
                in_wave_tie = best_split_idx[p_w] != s_w
                cross_ties = (old_i_w >= 0) & (best_sub[p_w] == old_b_w)
                if np.any(in_wave_tie) or np.any(cross_ties):
                    tied_parents = np.unique(p_w[in_wave_tie | cross_ties])
                    tied_mask = np.isin(p_w, tied_parents)
                    groups: dict[int, list[int]] = {}
                    for tp_i, ts_i, oi_i, ob_i in zip(
                        p_w[tied_mask].tolist(),
                        s_w[tied_mask].tolist(),
                        old_i_w[tied_mask].tolist(),
                        old_b_w[tied_mask].tolist(),
                    ):
                        cands = groups.setdefault(tp_i, [])
                        cands.append(ts_i)
                        if (
                            oi_i >= 0
                            and ob_i == float(best_sub[tp_i])
                            and oi_i not in cands
                        ):
                            cands.append(oi_i)
                    for tp_i, cands in groups.items():
                        best_split_idx[tp_i] = min(
                            cands,
                            key=lambda sid: tie_key_fn(
                                int(lefts[sid]), int(rights[sid])
                            ),
                        )

            np.subtract.at(remaining_splits, pm, 1)
            zero_pm = pm[remaining_splits[pm] == 0]
            if len(zero_pm):
                # O(|zero_pm|) zero-sort deduplication using finished slots.
                mark = -1 - np.arange(len(zero_pm), dtype=np.int32)
                remaining_splits[zero_pm] = mark
                done_multi = zero_pm[remaining_splits[zero_pm] == mark]
                scores[done_multi] = node_bonus[done_multi] + best_sub[done_multi]
                done_p = (
                    np.concatenate([p_single, done_multi])
                    if len(p_single)
                    else done_multi
                )
            else:
                done_p = p_single

        if not len(done_p):
            break

        # Only non-root internal clades notify parent splits.
        notify = done_p[done_p < n_clades]
        if not len(notify):
            break

        starts = dep_offsets[notify].astype(np.intp, copy=False)
        lens = (dep_offsets[notify + 1] - dep_offsets[notify]).astype(
            np.intp, copy=False
        )
        nz = lens > 0
        if not np.any(nz):
            break
        starts, lens = starts[nz], lens[nz]
        total = int(lens.sum())
        group_starts = np.empty(len(lens), dtype=np.intp)
        group_starts[0] = 0
        if len(lens) > 1:
            np.cumsum(lens[:-1], out=group_starts[1:])
        touched = dep_splits_by_child[
            np.arange(total, dtype=np.intp) + np.repeat(starts - group_starts, lens)
        ]

        np.subtract.at(split_unready, touched, 1)
        cand_ready = touched[split_unready[touched] == 0]
        if len(cand_ready):
            # O(|cand_ready|) zero-sort deduplication using finished slots.
            mark = -1 - np.arange(len(cand_ready), dtype=np.int32)
            split_unready[cand_ready] = mark
            ready_splits = cand_ready[split_unready[cand_ready] == mark].astype(
                idx_dtype, copy=False
            )
        else:
            ready_splits = np.empty(0, dtype=idx_dtype)

    if processed_splits != n_act_splits or not math.isfinite(float(scores[root_col])):
        raise ValueError("sDAG DP did not reach a finite score for the root")

    # Backtrack winning binary tree (2L - 1 nodes) from root_col.
    selected_set: set[int] = set()
    raw_selected_splits: dict[int, tuple[int, int]] = {}
    stack = [root_col]
    while stack:
        col = stack.pop()
        if col in selected_set:
            raise ValueError(f"backtracking visited clade column {col} twice")
        selected_set.add(col)
        if col in tip_taxon_by_col:
            continue
        sid = int(best_split_idx[col])
        if sid < 0:
            raise ValueError(f"selected internal column {col} has no backpointer")
        l_col, r_col = int(lefts[sid]), int(rights[sid])
        raw_selected_splits[col] = (l_col, r_col)
        stack.append(r_col)
        stack.append(l_col)

    if len(selected_set) != 2 * n_taxa - 1 or len(raw_selected_splits) != n_taxa - 1:
        raise ValueError("selected sDAG topology is not a binary tree")

    # Compute exact max_leaf and subtree size bottom-up in O(L) so child
    # ordering matches mrhipstr.py's bitset integer ordering without reading
    # clade bitsets: for disjoint sets, int_bitset(l) < int_bitset(r) iff
    # max_leaf(l) < max_leaf(r).
    postorder: list[int] = []
    po_stack: list[tuple[int, bool]] = [(root_col, False)]
    while po_stack:
        col, expanded = po_stack.pop()
        if expanded or col in tip_taxon_by_col:
            postorder.append(col)
        else:
            po_stack.append((col, True))
            l_col, r_col = raw_selected_splits[col]
            po_stack.append((r_col, False))
            po_stack.append((l_col, False))

    max_leaf: dict[int, int] = {}
    sub_size: dict[int, int] = {}
    selected_splits: dict[int, tuple[int, int]] = {}
    for col in postorder:
        if col in tip_taxon_by_col:
            max_leaf[col] = tip_taxon_by_col[col]
            sub_size[col] = 1
        else:
            l_col, r_col = raw_selected_splits[col]
            if max_leaf[l_col] > max_leaf[r_col]:
                l_col, r_col = r_col, l_col
            selected_splits[col] = (l_col, r_col)
            max_leaf[col] = max_leaf[r_col]
            sub_size[col] = sub_size[l_col] + sub_size[r_col]

    # In a laminar binary tree, (sub_size, max_leaf) is unique per clade and
    # matches mrhipstr.py's (bit_count, bitset_int) order verbatim.
    selected_columns = tuple(
        sorted(selected_set, key=lambda c: (sub_size[c], max_leaf[c]))
    )
    cols_in_consensus_tree = frozenset(c for c in selected_columns if c != root_col)
    log_clade_credibility = math.fsum(
        math.log(float(frequencies[c]))
        for c in selected_columns
        if c not in tip_taxon_by_col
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
        cols_in_consensus_tree=cols_in_consensus_tree,
        objective_score=float(scores[root_col]),
        log_clade_credibility=log_clade_credibility,
        majority_clade_count=majority_clade_count,
        majority_rule=majority_rule,
    )


def compute_sdag_mrhipstr_topology(
    *,
    facts: Any,
    summary: SdagSelectionSummary,
    adapter: SdagCladeAdapter | None = None,
    progress: Callable[[float], None] | None = None,
) -> SdagHipstrTopology:
    """Select an MrHIPSTR topology (majority-rule reward = 1e10) over sDAG."""
    return compute_sdag_hipstr_topology(
        facts=facts,
        summary=summary,
        majority_rule=True,
        adapter=adapter,
        progress=progress,
    )


# ---------------------------------------------------------------------------
# Serialization (matches mrhipstr.serialize_mrhipstr_tree format verbatim)
# ---------------------------------------------------------------------------


def _resolve_tip_labels_by_index(
    leaf_names: tuple[str, ...],
    canonical_translate: Mapping[object, object] | None,
) -> tuple[list[str], tuple[tuple[str, str], ...]]:
    if canonical_translate is not None and not isinstance(
        canonical_translate, Mapping
    ):
        raise TypeError("canonical_translate must be a mapping or None")
    if not canonical_translate:
        return [_quote_nexus_label(taxon) for taxon in leaf_names], ()

    token_by_taxon: dict[str, str] = {}
    seen_tokens: set[str] = set()
    for raw_token, raw_taxon in canonical_translate.items():
        token = _normalise_snapshot_taxon_name(raw_token)
        taxon = _normalise_snapshot_taxon_name(raw_taxon)
        if not token:
            raise ValueError("canonical Translate map contains an empty token")
        if token in seen_tokens:
            raise ValueError("canonical Translate map contains duplicate tokens")
        if taxon in token_by_taxon:
            raise ValueError(
                f"canonical Translate map assigns multiple tokens to taxon {taxon!r}"
            )
        seen_tokens.add(token)
        token_by_taxon[taxon] = token

    if set(token_by_taxon) != set(leaf_names):
        raise ValueError("canonical Translate map does not match leaf_names")

    entries = tuple((token_by_taxon[t], t) for t in leaf_names)
    if all(token == taxon for token, taxon in entries):
        entries = ()
    labels = [_format_nexus_token(token_by_taxon[t]) for t in leaf_names]
    return labels, entries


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
        if col == root_col:
            obs_count = summary.n_trees
            h_sum = summary.root_height_sum
        else:
            obs_count = int(summary.counts[col])
            h_sum = float(summary.height_sums[col])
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

    minimum_branch_length = (
        min(branch_lengths.values()) if branch_lengths else None
    )

    def node_suffix(col: int) -> str:
        annotations = []
        if col not in tip_taxon_by_col:
            annotations.append(
                "posterior=" + _format_finite_float(clade_frequencies[col])
            )
        annotations.append(
            "height_mean=" + _format_finite_float(mean_heights[col])
        )
        suffix = "[&" + ",".join(annotations) + "]"
        if col != root_col:
            suffix += ":" + _format_finite_float(branch_lengths[col])
        return suffix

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
        emit_stack.append(("text", node_suffix(col)))
        emit_stack.append(("text", ")"))
        emit_stack.append(("node", r_col))
        emit_stack.append(("text", ","))
        emit_stack.append(("node", l_col))

    newick = "".join(parts) + ";"
    tree_metadata = ",".join(
        (
            "lnCladeCred=" + _format_finite_float(topology.log_clade_credibility),
            "summaryMethod=MrHIPSTR",
            "heightMethod=mean",
            f"majorityClades={topology.majority_clade_count}",
            f"negativeBranches={negative_branch_count}",
        )
    )
    tree_line = f"tree {formatted_tree_name} [&{tree_metadata}] = [&R] {newick}"

    if nexus_preamble is None:
        preamble = _new_nexus_preamble(translate_entries)
    else:
        if not isinstance(nexus_preamble, bytes):
            raise TypeError("nexus_preamble must be bytes or None")
        preamble = nexus_preamble
        if not re.search(rb"(?i)\bbegin\s+trees\s*;", preamble):
            raise ValueError("nexus_preamble has no open Begin trees block")
        if preamble.rstrip().lower().endswith(b"end;"):
            raise ValueError("nexus_preamble already closes its final block")
        if not preamble.endswith(b"\n"):
            preamble += b"\n"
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
        minimum_branch_length=minimum_branch_length,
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
    """End-to-end pure integer-ID sDAG MrHIPSTR summary from rooted facts."""
    resolved = _resolve_adapter(facts, adapter)
    summary = aggregate_sdag_selection(
        facts, selected_rows, adapter=resolved, chunk_rows=chunk_rows
    )
    topology = compute_sdag_mrhipstr_topology(
        facts=facts, summary=summary, adapter=resolved
    )
    return serialize_sdag_mrhipstr_tree(
        topology=topology,
        summary=summary,
        canonical_translate=canonical_translate,
        nexus_preamble=nexus_preamble,
        tree_name=tree_name,
    )


# ---------------------------------------------------------------------------
# Cross-engine MrHIPSTR parity checker (legacy big-int vs. sDAG)
# ---------------------------------------------------------------------------


def compare_mrhipstr_trees(
    legacy_tree: MrHipstrTree,
    sdag_tree: SdagMrHipstrTree,
    *,
    clade_map: np.ndarray | None = None,
    atol: float = 1e-12,
) -> None:
    """Assert exact parity between legacy bitset MrHIPSTR and sDAG MrHIPSTR.

    Omit ``clade_map`` on a shared snapshot (e.g. v3 ``RootedFactsSnapshot``);
    for cross-representation checks, pass ``clade_map[sdag_col] -> legacy_col``.
    """
    if not isinstance(legacy_tree, MrHipstrTree):
        raise TypeError("legacy_tree must be a MrHipstrTree")
    if not isinstance(sdag_tree, SdagMrHipstrTree):
        raise TypeError("sdag_tree must be an SdagMrHipstrTree")

    t_old, t_new = legacy_tree.topology, sdag_tree.topology
    if t_new.majority_clade_count != t_old.majority_clade_count:
        raise ValueError(
            f"majority_clade_count mismatch: {t_old.majority_clade_count} vs {t_new.majority_clade_count}"
        )
    for field in ("objective_score", "log_clade_credibility"):
        v_old, v_new = getattr(t_old, field), getattr(t_new, field)
        if not math.isclose(v_new, v_old, rel_tol=1e-12, abs_tol=atol):
            raise ValueError(f"{field} mismatch: {v_old} vs {v_new}")
    if sdag_tree.negative_branch_count != legacy_tree.negative_branch_count:
        raise ValueError(
            f"negative_branch_count mismatch: {legacy_tree.negative_branch_count} vs {sdag_tree.negative_branch_count}"
        )
    mapped_cols = (
        frozenset(int(clade_map[c]) for c in t_new.cols_in_consensus_tree)
        if clade_map is not None
        else t_new.cols_in_consensus_tree
    )
    if mapped_cols != t_old.cols_in_consensus_tree:
        raise ValueError("selected consensus clade columns disagree")
    for field in ("newick", "tree_line", "nexus_bytes"):
        if getattr(sdag_tree, field) != getattr(legacy_tree, field):
            raise ValueError(f"serialized MrHIPSTR {field} differs")
