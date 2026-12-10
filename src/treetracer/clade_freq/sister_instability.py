"""Unified clade- and tip-level Sister-Clade Jaccard Instability.

Pure-NumPy engine over TreeTracer's rooted-facts split tables, decoupled from
clade storage via a 3-hook :class:`CladeBackend` (v3 bit-packed arrays today;
future RapidTrees ``clade_refs`` without touching the scoring core).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix

from ..rf.rooted_facts import (
    ROOTED_FACTS_FORMAT_VERSION,
    _npz_array,
    _npz_scalar,
    snapshot_has_rooted_facts,
)


_PACKED_JACCARD_THRESHOLD = 16
_SPARSE_BIT_RATIO = 5
_BINCOUNT_CHUNK_ROWS = 64
_POPCOUNT_CHUNK_ROWS = 4096

# Lowest set bit (0..7) and bit-population lookup tables for little-bit-order bytes.
_LOWEST_BIT = np.array(
    [0 if v == 0 else (v & -v).bit_length() - 1 for v in range(256)],
    dtype=np.int32,
)
_BYTE_POPCOUNT = np.bitwise_count(np.arange(256, dtype=np.uint8)).astype(np.int32)
_BIT_MASK = np.uint8(1) << np.arange(8, dtype=np.uint8)

_TSV_COLUMNS = (
    "taxon", "d_sis", "r2_sis", "n_eff_1", "n_eff_2", "n_eff_comb",
    "instab_1", "instab_2", "combined_instability",
    "n_sisters_1", "n_sisters_2", "n_sisters_comb",
    "p_cherry_1", "p_cherry_2", "top_sister_1", "top_sister_2",
)


@dataclass(frozen=True, slots=True)
class CladeInstabilityMetrics:
    """Sister-clade Jaccard instability metrics for one consensus clade."""

    clade_instability: float
    instab_1: float | None
    instab_2: float | None
    d_sis: float | None
    n_eff_comb: float = 1.0
    n_eff_1: float | None = None
    n_eff_2: float | None = None
    r2_sis: float | None = None


_STABLE_BOTH = CladeInstabilityMetrics(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0)
_STABLE_G1_ONLY = CladeInstabilityMetrics(0.0, 0.0, None, None, 1.0, 1.0, None, None)
_STABLE_G2_ONLY = CladeInstabilityMetrics(0.0, None, 0.0, None, 1.0, None, 1.0, None)


@dataclass(frozen=True, slots=True)
class CladeBackend:
    """Three-hook clade-storage backend for Sister-Clade Jaccard Instability.

    - ``tip_taxon_map(split_table)`` returns ``int32[n_clades]`` mapping each
      singleton tip column ID to its taxon index ``0..n_taxa-1`` (``-1`` for
      non-tips).
    - ``clade_sizes(cols)`` returns ``int32[len(cols)]`` clade leaf counts for
      the requested unique column IDs.
    - ``jaccard_quadratic_forms(sisters, sister_sizes, col_to_taxon, query_cols)``
      evaluates ``P[:, j]^T @ J(sisters) @ P[:, j]`` for every column ``j`` of
      ``query_cols`` (shape ``(k, q)``), returning ``float64[q]``.
    """

    n_clades: int
    n_taxa: int
    tip_taxon_map: Callable[[np.ndarray], np.ndarray]
    clade_sizes: Callable[[np.ndarray], np.ndarray]
    jaccard_quadratic_forms: Callable[
        [np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        np.ndarray,
    ]


def _divide_positive_inplace(
    num: np.ndarray, denom: np.ndarray, *, all_positive: bool
) -> np.ndarray:
    """In-place ``num / denom`` setting entries with ``denom <= 0`` to ``0.0``."""
    if all_positive:
        num /= denom
    else:
        pos = denom > 0.0
        np.divide(num, denom, out=num, where=pos)
        num *= pos
    return num


def _jaccard_from_intersections(
    inter: np.ndarray, sizes_f64: np.ndarray
) -> np.ndarray:
    """Convert ``inter[k, k]`` leaf intersections to Jaccard matrix in-place."""
    union = sizes_f64[:, None] + sizes_f64[None, :]
    union -= inter
    return _divide_positive_inplace(
        inter, union, all_positive=float(sizes_f64.min()) > 0.0
    )


def _effective_sisters(similarity: float) -> float:
    """Convert expected pairwise Jaccard similarity s = p^T J p to N_eff = 1 / s."""
    return float(max(1.0, 1.0 / max(float(similarity), 1e-12)))


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _between_r2(
    d_sis: float | None,
    i1: float | None,
    i2: float | None,
    m1: int,
    m2: int,
) -> float | None:
    """ANOVA between-group share of instability: 2*w1*w2*D_sis / (w1*I1 + w2*I2 + 2*w1*w2*D_sis)."""
    if d_sis is None or i1 is None or i2 is None or m1 <= 0 or m2 <= 0:
        return None
    total = float(m1 + m2)
    w1, w2 = float(m1) / total, float(m2) / total
    between = 2.0 * w1 * w2 * float(d_sis)
    denom = w1 * float(i1) + w2 * float(i2) + between
    if denom <= 1e-12:
        return 0.0
    return _clamp01(between / denom)


def _normalise_leaf_names(raw: Sequence[object]) -> tuple[str, ...]:
    return tuple(str(name).strip("'\"") for name in raw)


def _load_split_arrays(
    snapshot: object,
    *,
    packed_clades: np.ndarray | None = None,
    leaf_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Selectively read only v3 split arrays, skipping clade_columns and heights."""
    if not snapshot_has_rooted_facts(snapshot):
        raise ValueError("snapshot does not contain version-3 rooted facts")
    files = set(getattr(snapshot, "files", None) or snapshot.keys())  # type: ignore[union-attr]
    required = {
        "rooted_facts_format_version", "rooted_facts_n_clades",
        "rooted_facts_splits_per_tree", "rooted_facts_n_observed_splits",
        "rooted_facts_split_table", "rooted_facts_split_ids",
        *(("rooted_facts_packed_clades",) if packed_clades is None else ()),
        *(("rooted_facts_leaf_names",) if leaf_names is None else ()),
    }
    if missing := required.difference(files):
        raise ValueError(f"persisted rooted facts are missing: {', '.join(sorted(missing))}")
    if (ver := _npz_scalar(snapshot, "rooted_facts_format_version")) != ROOTED_FACTS_FORMAT_VERSION:
        raise ValueError(f"unsupported persisted rooted-facts format version {ver}; expected {ROOTED_FACTS_FORMAT_VERSION}")

    if leaf_names is None:
        raw_leaves = np.asarray(snapshot["rooted_facts_leaf_names"])
        if raw_leaves.ndim != 1 or raw_leaves.dtype.kind not in "US":
            raise ValueError("persisted rooted-facts leaf names must be text")
        leaf_names = raw_leaves
    leaves = _normalise_leaf_names(leaf_names)
    if (n_taxa := len(leaves)) < 2:
        raise ValueError("sister-clade instability requires at least two taxa")

    n_clades = _npz_scalar(snapshot, "rooted_facts_n_clades")
    splits_per_tree = _npz_scalar(snapshot, "rooted_facts_splits_per_tree")
    n_observed_splits = _npz_scalar(snapshot, "rooted_facts_n_observed_splits")
    if n_clades <= 0 or splits_per_tree != n_taxa - 1 or n_observed_splits <= 0:
        raise ValueError("persisted rooted facts have invalid split dimensions")

    packed_shape = (n_clades, (n_taxa + 7) // 8)
    if packed_clades is None:
        loaded_packed = _npz_array(snapshot, "rooted_facts_packed_clades", dtype=np.dtype(np.uint8), shape=packed_shape)
    else:
        loaded_packed = np.asarray(packed_clades)
        if loaded_packed.dtype != np.dtype(np.uint8) or loaded_packed.shape != packed_shape:
            raise ValueError("preloaded packed_clades disagrees with persisted rooted facts")

    split_table = _npz_array(snapshot, "rooted_facts_split_table", dtype=np.dtype(np.uint32), shape=(n_observed_splits, 3))
    split_ids = np.asarray(snapshot["rooted_facts_split_ids"])
    if split_ids.dtype != np.dtype(np.uint32) or split_ids.ndim != 2 or split_ids.shape[1] != splits_per_tree or split_ids.shape[0] < 1:
        raise ValueError("persisted 'rooted_facts_split_ids' has invalid dtype or shape")
    return loaded_packed, split_table, np.ascontiguousarray(split_ids), leaves


def _normalise_row_indices(
    row_indices: Sequence[int], n_trees: int, *, name: str
) -> np.ndarray:
    arr = np.asarray(row_indices)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise TypeError(f"{name} must be a 1-D sequence of integers")
    unique = np.unique(arr.astype(np.intp, copy=False))
    if unique[0] < 0 or unique[-1] >= n_trees:
        raise IndexError(f"{name} contains a row index outside [0, {n_trees})")
    return unique


def _bincount_splits(
    split_ids: np.ndarray, row_indices: np.ndarray, n_splits: int
) -> np.ndarray:
    counts = np.zeros(n_splits, dtype=np.int64)
    for start in range(0, len(row_indices), _BINCOUNT_CHUNK_ROWS):
        chunk = split_ids[row_indices[start : start + _BINCOUNT_CHUNK_ROWS]]
        counts += np.bincount(chunk.ravel(), minlength=n_splits)
    return counts


# ---------------------------------------------------------------------------
# v3 bit-packed clade backend
# ---------------------------------------------------------------------------


def _u64_popcount_rows(packed_2d: np.ndarray) -> np.ndarray:
    """Chunked hardware uint64 popcount per row of ``uint8[N, B]``."""
    n, b = packed_2d.shape
    if n == 0:
        return np.empty(0, dtype=np.int32)
    out = np.empty(n, dtype=np.int32)
    b64 = (b // 8) * 8
    for start in range(0, n, _POPCOUNT_CHUNK_ROWS):
        blk = np.ascontiguousarray(packed_2d[start : start + _POPCOUNT_CHUNK_ROWS])
        if b64:
            acc = np.bitwise_count(blk[:, :b64].view(np.uint64)).sum(
                axis=1, dtype=np.int32
            )
        else:
            acc = np.zeros(len(blk), dtype=np.int32)
        if b64 < b:
            acc += np.bitwise_count(blk[:, b64:]).sum(axis=1, dtype=np.int32)
        out[start : start + len(blk)] = acc
    return out


def _packed_active_or_bytes(int_sub: np.ndarray) -> np.ndarray:
    """Bitwise OR across rows of contiguous ``uint8[k, B]`` via uint64 SIMD."""
    b = int_sub.shape[1]
    b64 = (b // 8) * 8
    if b64:
        or_bytes = np.bitwise_or.reduce(
            int_sub[:, :b64].view(np.uint64), axis=0
        ).view(np.uint8)
        if b64 < b:
            or_bytes = np.concatenate(
                [or_bytes, np.bitwise_or.reduce(int_sub[:, b64:], axis=0)]
            )
        return or_bytes
    return np.bitwise_or.reduce(int_sub, axis=0)


def _extract_bits(
    packed_rows: np.ndarray,
    byte_cols: np.ndarray,
    bit_idx: np.ndarray,
    dtype: type[np.floating[Any]],
) -> np.ndarray:
    """Gather selected bit positions from ``uint8[k, B]`` into 0/1 ``dtype``."""
    tmp = packed_rows[:, byte_cols]
    tmp &= _BIT_MASK[bit_idx]
    bview = tmp.view(np.bool_)
    np.not_equal(tmp, 0, out=bview)
    return bview.astype(dtype)


def _packed_intersections(
    int_sub: np.ndarray,
    n_taxa: int,
    *,
    packed_threshold: int = _PACKED_JACCARD_THRESHOLD,
) -> np.ndarray:
    """Exact ``float64[k, k]`` pairwise leaf intersections on packed clade rows."""
    k, b = int_sub.shape
    or_bytes = _packed_active_or_bytes(int_sub)
    nz_bytes = np.flatnonzero(or_bytes)
    b_act = len(nz_bytes)
    if b_act == 0:
        return np.zeros((k, k), dtype=np.float64)

    if k <= packed_threshold:
        compact = np.ascontiguousarray(int_sub[:, nz_bytes])
        pad = (-b_act) & 7
        if pad:
            buf = np.zeros((k, b_act + pad), dtype=np.uint8)
            buf[:, :b_act] = compact
            u64 = buf.view(np.uint64)
        else:
            u64 = compact.view(np.uint64)
        return np.bitwise_count(u64[:, None, :] & u64[None, :, :]).sum(
            axis=2, dtype=np.float64
        )

    or_masks = or_bytes[nz_bytes]
    m_act = int(_BYTE_POPCOUNT[or_masks].sum())
    if m_act <= _SPARSE_BIT_RATIO * b_act:
        act = np.flatnonzero(np.unpackbits(or_masks, bitorder="little"))
        unpacked = _extract_bits(int_sub, nz_bytes[act >> 3], act & 7, np.float32)
    elif b_act == b:
        unpacked = np.unpackbits(int_sub, axis=1, bitorder="little")[
            :, :n_taxa
        ].astype(np.float32)
    else:
        unpacked = np.unpackbits(
            int_sub[:, nz_bytes], axis=1, bitorder="little"
        ).astype(np.float32)
    return (unpacked @ unpacked.T).astype(np.float64)


def _packed_pair_jaccard(
    packed_clades: np.ndarray,
    sisters: np.ndarray,
    s_arr: np.ndarray,
    is_ch: np.ndarray,
    col_to_taxon: np.ndarray,
) -> float:
    """Exact scalar Jaccard similarity for a pair of packed clades."""
    s0, s1 = int(s_arr[0]), int(s_arr[1])
    if is_ch[0] or is_ch[1]:
        ch_idx = 0 if is_ch[0] else 1
        t = int(col_to_taxon[sisters[ch_idx]])
        inter = float((int(packed_clades[sisters[1 - ch_idx], t >> 3]) >> (t & 7)) & 1)
    else:
        r0 = np.ascontiguousarray(packed_clades[sisters[0]])
        r1 = np.ascontiguousarray(packed_clades[sisters[1]])
        b64 = (len(r0) // 8) * 8
        inter = float(
            (int(np.bitwise_count(r0[:b64].view(np.uint64) & r1[:b64].view(np.uint64)).sum()) if b64 else 0)
            + (int(np.bitwise_count(r0[b64:] & r1[b64:]).sum()) if b64 < len(r0) else 0)
        )
    denom = float(s0 + s1) - inter
    return inter / denom if denom > 0.0 else 0.0


def _pairwise_jaccard(
    packed_clades: np.ndarray,
    sizes: np.ndarray,
    sisters: np.ndarray,
    n_taxa: int,
    *,
    packed_threshold: int = _PACKED_JACCARD_THRESHOLD,
) -> np.ndarray:
    """Full ``k x k`` pairwise Jaccard matrix on bit-packed clades."""
    k = len(sisters)
    if k <= 1:
        return np.ones((k, k), dtype=np.float64)
    subset = np.ascontiguousarray(packed_clades[sisters])
    s = sizes[sisters].astype(np.float64)
    inter = _packed_intersections(
        subset, n_taxa, packed_threshold=packed_threshold
    )
    return _jaccard_from_intersections(inter, s)


def packed_clades_backend(
    packed_clades: np.ndarray,
    n_taxa: int,
    *,
    packed_threshold: int = _PACKED_JACCARD_THRESHOLD,
) -> CladeBackend:
    """Build a :class:`CladeBackend` over v3 bit-packed ``packed_clades``."""
    n_clades = int(packed_clades.shape[0])

    def _tip_taxon_map(split_table: np.ndarray) -> np.ndarray:
        col_to_taxon = np.full(n_clades, -1, dtype=np.int32)
        if n_clades == 0:
            return col_to_taxon
        # Split parents always have size >= 2; only popcount non-parent candidates.
        is_non_parent = np.ones(n_clades, dtype=np.bool_)
        if len(split_table):
            parents = split_table[:, 0]
            is_non_parent[parents[parents < n_clades]] = False
        cand = np.flatnonzero(is_non_parent)
        if not len(cand):
            return col_to_taxon
        tip_cols = cand[_u64_popcount_rows(packed_clades[cand]) == 1]
        if len(tip_cols):
            tip_packed = np.ascontiguousarray(packed_clades[tip_cols])
            fb = np.argmax(tip_packed != 0, axis=1)
            col_to_taxon[tip_cols] = (
                8 * fb + _LOWEST_BIT[tip_packed[np.arange(len(tip_cols)), fb]]
            )
        return col_to_taxon

    def _clade_sizes(cols: np.ndarray) -> np.ndarray:
        if len(cols) == 0:
            return np.empty(0, dtype=np.int32)
        return _u64_popcount_rows(packed_clades[cols])

    def _jaccard_quadratic_forms(
        sisters: np.ndarray,
        s_arr: np.ndarray,
        col_to_taxon: np.ndarray,
        query_cols: np.ndarray,
    ) -> np.ndarray:
        k = len(sisters)
        is_ch = s_arr == 1
        n_ch = int(np.count_nonzero(is_ch))

        if n_ch == k:
            return np.einsum("ij,ij->j", query_cols, query_cols)

        if k == 2:
            j01 = _packed_pair_jaccard(packed_clades, sisters, s_arr, is_ch, col_to_taxon)
            p0, p1 = query_cols[0], query_cols[1]
            return (int(s_arr[0]) > 0) * p0 * p0 + (int(s_arr[1]) > 0) * p1 * p1 + 2.0 * j01 * p0 * p1

        # Block form for k >= 3 (avoids building full k x k J when cherries exist):
        #   v^T J v = ||v_c||^2 + 2 v_i^T (C v_c) + v_i^T J_ii v_i
        if n_ch == 0:
            p_i = query_cols
            int_sub = np.ascontiguousarray(packed_clades[sisters])
            int_sizes = s_arr.astype(np.float64)
            quads = np.zeros(query_cols.shape[1], dtype=np.float64)
        else:
            ch_pos = np.flatnonzero(is_ch)
            int_pos = np.flatnonzero(~is_ch)
            p_c, p_i = query_cols[ch_pos], query_cols[int_pos]
            int_sub = np.ascontiguousarray(packed_clades[sisters[int_pos]])
            int_sizes = s_arr[int_pos].astype(np.float64)
            ch_taxa = col_to_taxon[sisters[ch_pos]]
            ci_j = _extract_bits(int_sub, ch_taxa >> 3, ch_taxa & 7, np.float64)
            _divide_positive_inplace(
                ci_j, int_sizes[:, None], all_positive=float(int_sizes.min()) > 0.0
            )
            quads = np.einsum("ij,ij->j", p_c, p_c) + 2.0 * np.einsum(
                "ij,ij->j", p_i, ci_j @ p_c
            )
            if len(int_pos) == 1:
                return quads + (p_i[0] * p_i[0] if int_sizes[0] > 0.0 else 0.0)

        inter_ii = _packed_intersections(
            int_sub, n_taxa, packed_threshold=packed_threshold
        )
        j_ii = _jaccard_from_intersections(inter_ii, int_sizes)
        return quads + np.einsum("ij,ij->j", p_i, j_ii @ p_i)

    return CladeBackend(
        n_clades=n_clades,
        n_taxa=n_taxa,
        tip_taxon_map=_tip_taxon_map,
        clade_sizes=_clade_sizes,
        jaccard_quadratic_forms=_jaccard_quadratic_forms,
    )


# ---------------------------------------------------------------------------
# Representation-agnostic instability scoring engine
# ---------------------------------------------------------------------------


def _format_pct(prob: float) -> str:
    if prob >= 1.0 - 1e-12:
        return "100%"
    pct = round(prob * 100)
    if pct >= 100:
        return ">99%"
    if pct <= 0:
        return "<1%"
    return f"{pct}%"


def _fmt_sister(m: int, p: float) -> str:
    return f"{m}-tip {'cherry' if m == 1 else 'sister'} ({_format_pct(p)})"


def _format_top_sisters(
    sisters: np.ndarray,
    probs: np.ndarray | None,
    *,
    sizes: np.ndarray,
    sister_sizes: np.ndarray | None = None,
) -> str:
    if probs is None or len(probs) == 0:
        return "—"
    if len(probs) == 1:
        p0 = float(probs[0])
        if p0 <= 0.0:
            return "—"
        m = int(sister_sizes[0]) if sister_sizes is not None else int(sizes[int(sisters[0])])
        return _fmt_sister(m, p0)
    big = (probs >= 0.05).nonzero()[0]
    n_big = len(big)
    if n_big:
        if n_big == 1:
            i = int(big[0])
            m = int(sister_sizes[i]) if sister_sizes is not None else int(sizes[int(sisters[i])])
            return _fmt_sister(m, float(probs[i]))
        s_src = sister_sizes if sister_sizes is not None else sizes[sisters]
        ps = probs[big].tolist()
        ms = s_src[big].tolist()
        cs = sisters[big].tolist()
        if n_big == 2:
            p0, p1 = ps[0], ps[1]
            m0, m1 = ms[0], ms[1]
            if (-p0, m0, cs[0]) > (-p1, m1, cs[1]):
                p0, p1, m0, m1 = p1, p0, m1, m0
            return f"{_fmt_sister(m0, p0)}, {_fmt_sister(m1, p1)}"
        # Single linear scan for top 2 (avoids sort + lambda on small candidate sets).
        k0 = (-ps[0], ms[0], cs[0])
        k1 = (-ps[1], ms[1], cs[1])
        best0, best1 = ((k0, ps[0], ms[0]), (k1, ps[1], ms[1])) if k0 <= k1 else ((k1, ps[1], ms[1]), (k0, ps[0], ms[0]))
        for p, m, c in zip(ps[2:], ms[2:], cs[2:]):
            key = (-p, m, c)
            if key < best0[0]:
                best1, best0 = best0, (key, p, m)
            elif key < best1[0]:
                best1 = (key, p, m)
        return f"{_fmt_sister(best0[2], best0[1])}, {_fmt_sister(best1[2], best1[1])}"
    max_p = float(probs.max())
    if max_p <= 0.0:
        return "—"
    tied = (probs == max_p).nonzero()[0]
    s_src = sister_sizes if sister_sizes is not None else sizes[sisters]
    m0 = int(s_src[int(tied[0])]) if len(tied) == 1 else min(zip(s_src[tied].tolist(), sisters[tied].tolist()))[0]
    return _fmt_sister(m0, max_p)


def _score_sim(sim: float | None) -> tuple[float | None, float | None]:
    if sim is None:
        return None, None
    return _clamp01(1.0 - sim), _effective_sisters(sim)


def compute_sister_instability(
    *,
    backend: CladeBackend,
    split_table: np.ndarray,
    split_ids: np.ndarray,
    leaf_names: Sequence[str],
    row_indices_1: Sequence[int],
    row_indices_2: Sequence[int],
    clade_columns: Sequence[int] = (),
    progress: Callable[[float], None] | None = None,
) -> tuple[dict[int, CladeInstabilityMetrics], list[dict[str, Any]]]:
    """Compute unified clade- and tip-level instability via ``backend``."""
    leaves = _normalise_leaf_names(leaf_names)
    n_clades = backend.n_clades
    n_splits = int(split_table.shape[0])

    r1 = _normalise_row_indices(row_indices_1, split_ids.shape[0], name="row_indices_1")
    r2 = _normalise_row_indices(row_indices_2, split_ids.shape[0], name="row_indices_2")
    r_comb = np.union1d(r1, r2)

    col_to_taxon = np.asarray(backend.tip_taxon_map(split_table), dtype=np.int32)
    tip_cols = np.flatnonzero(col_to_taxon >= 0)

    cons_cols = {int(c) for c in clade_columns}
    if any(c < 0 or c >= n_clades for c in cons_cols):
        raise IndexError(f"clade column outside [0, {n_clades})")

    target_mask = np.zeros(n_clades, dtype=np.bool_)
    target_mask[tip_cols] = True
    if cons_cols:
        target_mask[sorted(cons_cols)] = True

    c1 = _bincount_splits(split_ids, r1, n_splits)
    c2 = _bincount_splits(split_ids, r2, n_splits)
    c_comb = (
        (c1 + c2)
        if len(r_comb) == len(r1) + len(r2)
        else _bincount_splits(split_ids, r_comb, n_splits)
    )

    active = np.flatnonzero(c_comb > 0)
    if not len(active):
        return {}, []

    left = split_table[active, 1]
    right = split_table[active, 2]
    # Independent left/right masks so cherries and consensus-clade pairs emit both sides.
    left_hits = np.flatnonzero(target_mask[left])
    right_hits = np.flatnonzero(target_mask[right])

    target_cols = np.concatenate([left[left_hits], right[right_hits]])
    if not len(target_cols):
        return {}, []
    sister_cols = np.concatenate([right[left_hits], left[right_hits]])
    hit_splits = np.concatenate([active[left_hits], active[right_hits]])

    n_hits = len(target_cols)
    if n_hits < (1 << 31) and n_clades < (1 << 31):
        csr = coo_matrix(
            (
                np.zeros(n_hits, dtype=np.uint8),
                (
                    target_cols.astype(np.int32, copy=False),
                    np.arange(n_hits, dtype=np.int32),
                ),
            ),
            shape=(n_clades, n_hits),
        ).tocsr()
        indptr = csr.indptr
        order = csr.indices
        sister_cols = sister_cols[order]
        hit_splits = hit_splits[order]
        uniq_targets = np.flatnonzero(np.diff(indptr))
        starts = indptr[uniq_targets]
        ends = indptr[uniq_targets + 1]
    else:
        order = np.argsort(target_cols, kind="stable")
        target_cols = target_cols[order]
        sister_cols = sister_cols[order]
        hit_splits = hit_splits[order]
        boundaries = np.concatenate(
            [[0], np.flatnonzero(target_cols[1:] != target_cols[:-1]) + 1, [n_hits]]
        )
        starts = boundaries[:-1]
        ends = boundaries[1:]
        uniq_targets = target_cols[starts]

    n1_stream = c1[hit_splits]
    n2_stream = c2[hit_splits]
    nc_stream = c_comb[hit_splits]

    sizes = np.zeros(n_clades, dtype=np.int32)
    sizes[tip_cols] = 1
    seen_sis = np.zeros(n_clades, dtype=np.bool_)
    seen_sis[sister_cols] = True
    seen_sis[tip_cols] = False
    need_sis = seen_sis.nonzero()[0]
    if len(need_sis):
        sizes[need_sis] = backend.clade_sizes(need_sis)

    sis_sizes_all = sizes[sister_cols]
    is_cherry_all = sis_sizes_all == 1
    k_all = ends - starts
    m1_all = np.add.reduceat(n1_stream, starts)
    m2_all = np.add.reduceat(n2_stream, starts)
    mc_all = np.add.reduceat(nc_stream, starts)
    n_ch_all = np.add.reduceat(is_cherry_all, starts, dtype=np.int32)

    # Precompute all query vectors [p_comb, p1, p2, p1 - p2] in one vectorized pass
    # so the k>=2 loop slices zero-copy views instead of allocating per target.
    q_all = np.empty((n_hits, 4), dtype=np.float64)
    q_all[:, 0] = nc_stream / np.repeat(mc_all.astype(np.float64), k_all)
    q_all[:, 1] = n1_stream / np.repeat(np.maximum(m1_all, 1).astype(np.float64), k_all)
    q_all[:, 2] = n2_stream / np.repeat(np.maximum(m2_all, 1).astype(np.float64), k_all)
    q_all[:, 3] = q_all[:, 1] - q_all[:, 2]

    n_sis1_all = np.add.reduceat(n1_stream > 0, starts, dtype=np.int32)
    n_sis2_all = np.add.reduceat(n2_stream > 0, starts, dtype=np.int32)
    pch1_all = np.add.reduceat(np.where(is_cherry_all, q_all[:, 1], 0.0), starts)
    pch2_all = np.add.reduceat(np.where(is_cherry_all, q_all[:, 2], 0.0), starts)

    eval_quads = backend.jaccard_quadratic_forms
    clade_metrics: dict[int, CladeInstabilityMetrics] = {}
    tip_rows: list[dict[str, Any]] = []

    # Fast-path k == 1 (fixed single sister): share frozen metric singletons, zero NumPy calls.
    n_targets = len(uniq_targets)
    k1_idx = np.flatnonzero(k_all == 1)
    n_k1 = len(k1_idx)
    if n_k1:
        k1_targets = uniq_targets[k1_idx]
        k1_starts = starts[k1_idx]
        for idx, (t_col, m1, m2, taxon_index, sz) in enumerate(
            zip(
                k1_targets.tolist(),
                m1_all[k1_idx].tolist(),
                m2_all[k1_idx].tolist(),
                col_to_taxon[k1_targets].tolist(),
                sis_sizes_all[k1_starts].tolist(),
            )
        ):
            if progress is not None and (idx & 255) == 0:
                progress(idx / n_targets)
            if t_col in cons_cols:
                clade_metrics[t_col] = (
                    _STABLE_BOTH
                    if (m1 > 0 and m2 > 0)
                    else (_STABLE_G1_ONLY if m1 > 0 else _STABLE_G2_ONLY)
                )
            if taxon_index >= 0:
                p_ch = 1.0 if sz == 1 else 0.0
                top_lbl = f"{sz}-tip {'cherry' if sz == 1 else 'sister'} (100%)"
                tip_rows.append(
                    {
                        "taxon_index": taxon_index,
                        "taxon": leaves[taxon_index],
                        "column_j": t_col,
                        "d_sis": 0.0,
                        "r2_sis": 0.0,
                        "n_eff_1": 1.0,
                        "n_eff_2": 1.0,
                        "n_eff_comb": 1.0,
                        "instab_1": 0.0,
                        "instab_2": 0.0,
                        "combined_instability": 0.0,
                        "n_sisters_1": 1 if m1 > 0 else 0,
                        "n_sisters_2": 1 if m2 > 0 else 0,
                        "n_sisters_comb": 1,
                        "p_cherry_1": p_ch if m1 > 0 else 0.0,
                        "p_cherry_2": p_ch if m2 > 0 else 0.0,
                        "top_sister_1": top_lbl if m1 > 0 else "—",
                        "top_sister_2": top_lbl if m2 > 0 else "—",
                    }
                )

    kge2_idx = np.flatnonzero(k_all >= 2)
    if len(kge2_idx):
        k2_targets = uniq_targets[kge2_idx]
        for idx, (
            target_col, lo, hi, m1, m2, n_ch, n_s1, n_s2, pch1, pch2, taxon_index
        ) in enumerate(
            zip(
                k2_targets.tolist(),
                starts[kge2_idx].tolist(),
                ends[kge2_idx].tolist(),
                m1_all[kge2_idx].tolist(),
                m2_all[kge2_idx].tolist(),
                n_ch_all[kge2_idx].tolist(),
                n_sis1_all[kge2_idx].tolist(),
                n_sis2_all[kge2_idx].tolist(),
                pch1_all[kge2_idx].tolist(),
                pch2_all[kge2_idx].tolist(),
                col_to_taxon[k2_targets].tolist(),
            )
        ):
            if progress is not None and (idx & 255) == 0:
                progress((n_k1 + idx) / n_targets)
            k = hi - lo
            sisters = sister_cols[lo:hi]
            s_arr = sis_sizes_all[lo:hi]
            both_groups = m1 > 0 and m2 > 0
            query_cols = q_all[lo:hi] if both_groups else q_all[lo:hi, :1]

            # All-cherry sisters are pairwise disjoint (J = I) for every representation.
            quads = (
                (query_cols * query_cols).sum(axis=0)
                if n_ch == k
                else eval_quads(sisters, s_arr, col_to_taxon, query_cols)
            )
            if both_groups:
                sim_c, sim_1, sim_2, q_diff = quads.tolist()
                d_sis: float | None = _clamp01(0.5 * q_diff)
            else:
                sim_c = float(quads[0])
                sim_1 = sim_c if m1 > 0 else None
                sim_2 = sim_c if m2 > 0 else None
                d_sis = None

            i_comb = _clamp01(1.0 - sim_c)
            n_eff_comb = _effective_sisters(sim_c)
            i1, n_eff_1 = _score_sim(sim_1)
            i2, n_eff_2 = _score_sim(sim_2)
            r2_sis = _between_r2(d_sis, i1, i2, m1, m2)

            if target_col in cons_cols:
                clade_metrics[target_col] = CladeInstabilityMetrics(
                    i_comb, i1, i2, d_sis, n_eff_comb, n_eff_1, n_eff_2, r2_sis
                )

            if taxon_index >= 0:
                p1_vec = q_all[lo:hi, 1] if m1 > 0 else None
                p2_vec = q_all[lo:hi, 2] if m2 > 0 else None
                tip_rows.append(
                    {
                        "taxon_index": taxon_index,
                        "taxon": leaves[taxon_index],
                        "column_j": target_col,
                        "d_sis": float(d_sis or 0.0),
                        "r2_sis": float(r2_sis or 0.0),
                        "n_eff_1": float(n_eff_1 if n_eff_1 is not None else 1.0),
                        "n_eff_2": float(n_eff_2 if n_eff_2 is not None else 1.0),
                        "n_eff_comb": n_eff_comb,
                        "instab_1": float(i1 or 0.0),
                        "instab_2": float(i2 or 0.0),
                        "combined_instability": i_comb,
                        "n_sisters_1": n_s1,
                        "n_sisters_2": n_s2,
                        "n_sisters_comb": k,
                        "p_cherry_1": _clamp01(pch1) if m1 > 0 else 0.0,
                        "p_cherry_2": _clamp01(pch2) if m2 > 0 else 0.0,
                        "top_sister_1": _format_top_sisters(
                            sisters, p1_vec, sizes=sizes, sister_sizes=s_arr
                        ),
                        "top_sister_2": _format_top_sisters(
                            sisters, p2_vec, sizes=sizes, sister_sizes=s_arr
                        ),
                    }
                )

    tip_rows.sort(
        key=lambda row: (-row["d_sis"], -row["combined_instability"], row["taxon"])
    )
    return clade_metrics, tip_rows


def compute_sister_instability_from_arrays(
    *,
    packed_clades: np.ndarray,
    split_table: np.ndarray,
    split_ids: np.ndarray,
    leaf_names: Sequence[str],
    row_indices_1: Sequence[int],
    row_indices_2: Sequence[int],
    clade_columns: Sequence[int] = (),
    packed_threshold: int = _PACKED_JACCARD_THRESHOLD,
    progress: Callable[[float], None] | None = None,
) -> tuple[dict[int, CladeInstabilityMetrics], list[dict[str, Any]]]:
    """Compute unified clade- and tip-level Sister-Clade Jaccard Instability."""
    leaves = _normalise_leaf_names(leaf_names)
    backend = packed_clades_backend(
        packed_clades, len(leaves), packed_threshold=packed_threshold
    )
    return compute_sister_instability(
        backend=backend,
        split_table=split_table,
        split_ids=split_ids,
        leaf_names=leaves,
        row_indices_1=row_indices_1,
        row_indices_2=row_indices_2,
        clade_columns=clade_columns,
        progress=progress,
    )


def compute_sister_instability_from_npz(
    snapshot: object,
    *,
    row_indices_1: Sequence[int],
    row_indices_2: Sequence[int],
    clade_columns: Sequence[int] = (),
    packed_clades: np.ndarray | None = None,
    leaf_names: Sequence[str] | None = None,
    packed_threshold: int = _PACKED_JACCARD_THRESHOLD,
    progress: Callable[[float], None] | None = None,
) -> tuple[dict[int, CladeInstabilityMetrics], list[dict[str, Any]]]:
    """Load minimal v3 split arrays from ``snapshot`` and compute instability."""
    loaded_packed, split_table, split_ids, leaves = _load_split_arrays(
        snapshot, packed_clades=packed_clades, leaf_names=leaf_names
    )
    return compute_sister_instability_from_arrays(
        packed_clades=loaded_packed,
        split_table=split_table,
        split_ids=split_ids,
        leaf_names=leaves,
        row_indices_1=row_indices_1,
        row_indices_2=row_indices_2,
        clade_columns=clade_columns,
        packed_threshold=packed_threshold,
        progress=progress,
    )


def resolve_n_eff(n_eff: float | None, instab: float | None) -> float | None:
    """Return effective disjoint sisters N_eff = 1/(1 - I), preferring direct value."""
    if n_eff is not None:
        return max(1.0, float(n_eff))
    return None if instab is None else _effective_sisters(1.0 - float(instab))


def resolve_r2_sis(row: dict[str, Any]) -> float | None:
    """Return between-group share R^2 in [0, 1], or None when total instability is 0."""
    i1 = float(row.get("instab_1") or 0.0)
    i2 = float(row.get("instab_2") or 0.0)
    d = float(row.get("d_sis") or 0.0)
    if max(i1, i2, d) <= 1e-12:
        return None
    direct = row.get("r2_sis")
    if direct is not None:
        return _clamp01(float(direct))
    return _between_r2(d, i1, i2, 1, 1)


def format_tip_instability_tsv(tip_rows: Sequence[dict[str, Any]]) -> str:
    """Serialize all tip instability rows to a tab-separated string."""
    clean = lambda v: str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    f6 = lambda v: f"{float(v):.6f}"
    lines = ["\t".join(_TSV_COLUMNS)]
    for row in tip_rows:
        lines.append("\t".join((
            clean(row["taxon"]),
            f6(row["d_sis"]),
            f6(resolve_r2_sis(row) or 0.0),
            f6(resolve_n_eff(row.get("n_eff_1"), row.get("instab_1", 0.0))),
            f6(resolve_n_eff(row.get("n_eff_2"), row.get("instab_2", 0.0))),
            f6(resolve_n_eff(row.get("n_eff_comb"), row.get("combined_instability", 0.0))),
            *(f6(row[k]) for k in ("instab_1", "instab_2", "combined_instability")),
            *(str(int(row[k])) for k in ("n_sisters_1", "n_sisters_2", "n_sisters_comb")),
            *(f6(row[k]) for k in ("p_cherry_1", "p_cherry_2")),
            clean(row["top_sister_1"]),
            clean(row["top_sister_2"]),
        )))
    return "\n".join(lines) + "\n"
