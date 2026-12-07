"""Representation-agnostic sDAG rooted-facts derivation engine.

Both v3 bit-packed snapshots (:mod:`~treetracer.rf.rooted_facts`) and future
v4 compact clade-ref snapshots share this engine, supplying only a four-array
:class:`CladeCatalog` (``sizes``, ``first``, ``h_lo``, ``h_hi``):

- Internal clades in each tree are bucketed by ``(min_leaf, size)`` in
  ``O(N)`` via SciPy's C++ ``coo_matrix.tocsr()`` (no ``O(N log N)`` sorts).
- Per-tree right children are matched via batched 25%-load Fibonacci
  open-addressing tables with 128-bit Zobrist XOR disambiguation.
- Observed binary splits are deduplicated in streaming order with
  ``(parent << 32) | lo`` keys (supporting up to ``2^32 - 1`` clades) and
  verified in ``O(S)`` via exact cardinality + 128-bit XOR + ``min_leaf``
  invariants.
- Large inputs share one core-aware ``ThreadPoolExecutor`` (capped at 4
  threads, or 2 above 4M clades where random catalog gathers saturate memory
  bandwidth).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import threading

import numpy as np
from scipy.sparse import coo_matrix


# Fixed seed for the two independent 64-bit Zobrist weight tables (128-bit hash).
_HASH_SEED = 20251001

# 64-bit Fibonacci hashing multiplier (floor(2^64 / phi)) and empty uint32 slot.
_FIB_HASH_MULT = np.uint64(11400714819323198485)
_EMPTY_SLOT = np.uint32(0xFFFF_FFFF)

# Trees are derived in L2-friendly blocks (~512K clade entries).
_BLOCK_ENTRIES = 1 << 19

# Threading thresholds: keep small jobs single-threaded and cap huge (>4M clades)
# catalogs at 2 threads where random catalog gathers saturate memory bandwidth.
_PARALLEL_MIN_ENTRIES = 200_000
_LARGE_CATALOG_CLADES = 4_000_000


@dataclass(frozen=True, slots=True)
class CladeCatalog:
    """Representation-agnostic per-clade lookup tables (index ``n_clades`` = root)."""

    sizes: np.ndarray  # uint32[n_clades + 1]
    first: np.ndarray  # uint32[n_clades + 1] (minimum taxon index)
    h_lo: np.ndarray   # uint64[n_clades + 1]
    h_hi: np.ndarray   # uint64[n_clades + 1]


@dataclass(frozen=True, slots=True)
class DerivedRootedFacts:
    """Read-only heights and observed split tables returned by :func:`derive_rooted_facts`."""

    node_heights: np.ndarray  # float32[n_trees, 2*n_taxa - 2]
    root_heights: np.ndarray  # float32[n_trees]
    split_ids: np.ndarray     # uint32[n_trees, n_taxa - 1]
    split_table: np.ndarray   # uint32[n_observed_splits, 3]


def zobrist_weights(
    n_taxa: int,
    *,
    seed: int = _HASH_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two independent ``uint64[n_taxa]`` Zobrist weight arrays (128-bit hash)."""
    rng = np.random.default_rng(seed)
    w_lo = np.frombuffer(rng.bytes(8 * n_taxa), dtype=np.uint64).copy()
    w_hi = np.frombuffer(rng.bytes(8 * n_taxa), dtype=np.uint64).copy()
    return w_lo, w_hi


def _default_worker_count(
    n_entries: int,
    n_clades: int,
    *,
    cpu_count: int | None = None,
) -> int:
    """Choose worker threads from core count: <4 -> 1, 4-5 -> 2, 6+ -> 4 (cap 2 if >4M clades)."""
    if n_entries < _PARALLEL_MIN_ENTRIES:
        return 1
    cores = (os.cpu_count() or 1) if cpu_count is None else cpu_count
    if cores >= 6:
        workers = 4
    elif cores >= 4:
        workers = 2
    else:
        workers = 1
    if n_clades > _LARGE_CATALOG_CLADES:
        workers = min(workers, 2)
    return workers


def _lookup_tree_right_children(
    cand_cols: np.ndarray,
    cand_pos: np.ndarray,
    cand_h_lo: np.ndarray,
    cand_h_hi: np.ndarray,
    right_h_lo: np.ndarray,
    right_h_hi: np.ndarray,
    *,
    table_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Match all trees' ``n_splits`` right-child hashes via batched Fibonacci hashing.

    Packs per-tree ~25% load Fibonacci tables into one flat buffer so every tree
    in the block is inserted and probed in vectorized passes with a pass-0
    empty-table fast path, resolving any 64-bit ``h_lo`` tie via ``h_hi``.
    """
    bt, n_splits = cand_cols.shape
    bits = max(2, (n_splits * 4).bit_length())
    cap = 1 << bits
    mask = cap - 1
    shift = np.uint64(64 - bits)
    total_q = bt * n_splits
    total_slots = bt * cap
    slot_dtype = np.int32 if total_slots < (1 << 31) else np.intp

    if table_buf is not None and table_buf.size >= total_slots:
        table = table_buf[:total_slots]
    else:
        table = np.empty(total_slots, dtype=np.uint32)
    table.fill(_EMPTY_SLOT)

    fc_lo = np.ascontiguousarray(cand_h_lo).ravel()
    fc_hi = np.ascontiguousarray(cand_h_hi).ravel()
    fr_lo = np.ascontiguousarray(right_h_lo).ravel()
    fr_hi = np.ascontiguousarray(right_h_hi).ravel()

    base_off = np.repeat(np.arange(bt, dtype=slot_dtype) * cap, n_splits)
    with np.errstate(over="ignore"):
        cand_init = ((fc_lo * _FIB_HASH_MULT) >> shift).astype(slot_dtype) + base_off
        right_init = ((fr_lo * _FIB_HASH_MULT) >> shift).astype(slot_dtype) + base_off

    # Pass-0 insert into empty table (resolves ~80-90% of candidates without probing).
    all_idx = np.arange(total_q, dtype=np.uint32)
    table[cand_init] = all_idx
    miss = table[cand_init] != all_idx
    if np.any(miss):
        rem = all_idx[miss]
        slots = cand_init[miss]
        tree_base = slots & ~mask
        slots = tree_base | ((slots + 1) & mask)
        while len(rem):
            e_idx = np.flatnonzero(table[slots] == _EMPTY_SLOT)
            if e_idx.size:
                er = rem[e_idx]
                es = slots[e_idx]
                table[es] = er
                won = table[es] == er
                keep = np.ones(len(rem), dtype=np.bool_)
                keep[e_idx[won]] = False
                rem = rem[keep]
                tree_base = tree_base[keep]
                slots = tree_base | ((slots[keep] + 1) & mask)
            else:
                slots = tree_base | ((slots + 1) & mask)

    # Pass-0 probe (resolves ~80-90% of right-child queries in one lookup).
    cand = table[right_init]
    if np.any(cand == _EMPTY_SLOT):
        raise ValueError("rooted clade rows do not form binary trees")
    ok = (fc_lo[cand] == fr_lo) & (fc_hi[cand] == fr_hi)
    if not np.all(ok):
        q_idx = np.flatnonzero(~ok).astype(slot_dtype)
        q_slots = right_init[q_idx]
        q_base = q_slots & ~mask
        q_slots = q_base | ((q_slots + 1) & mask)
        while q_idx.size:
            c2 = table[q_slots]
            if np.any(c2 == _EMPTY_SLOT):
                raise ValueError("rooted clade rows do not form binary trees")
            ok2 = (fc_lo[c2] == fr_lo[q_idx]) & (fc_hi[c2] == fr_hi[q_idx])
            if np.any(ok2):
                cand[q_idx[ok2]] = c2[ok2]
                m2 = ~ok2
                q_idx = q_idx[m2]
                q_base = q_base[m2]
                q_slots = q_base | ((q_slots[m2] + 1) & mask)
            else:
                q_slots = q_base | ((q_slots + 1) & mask)

    return (
        cand_cols.ravel()[cand].reshape(bt, n_splits),
        cand_pos.ravel()[cand].reshape(bt, n_splits),
    )


class _SplitHashTable:
    """Streaming Fibonacci open-addressing deduplicator for ``(parent << 32) | lo`` keys."""

    def __init__(self, expected_splits: int) -> None:
        exp = max(16, int(expected_splits))
        bits = max(4, (exp * 3).bit_length())
        self.cap = 1 << bits
        self.mask = self.cap - 1
        self.shift = np.uint64(64 - bits)
        self.table = np.full(self.cap, _EMPTY_SLOT, dtype=np.uint32)
        self.uniq_keys = np.empty(exp, dtype=np.uint64)
        self.uniq_hi = np.empty(exp, dtype=np.uint32)
        self.n_found = 0

    def _ensure_uniq_cap(self, need: int) -> None:
        if need <= self.uniq_keys.size:
            return
        new_cap = max(need, self.uniq_keys.size * 2)
        new_keys = np.empty(new_cap, dtype=np.uint64)
        new_hi = np.empty(new_cap, dtype=np.uint32)
        if self.n_found:
            new_keys[: self.n_found] = self.uniq_keys[: self.n_found]
            new_hi[: self.n_found] = self.uniq_hi[: self.n_found]
        self.uniq_keys = new_keys
        self.uniq_hi = new_hi

    def _rehash(self, new_cap: int) -> None:
        bits = new_cap.bit_length() - 1
        mask = new_cap - 1
        shift = np.uint64(64 - bits)
        table = np.full(new_cap, _EMPTY_SLOT, dtype=np.uint32)
        if self.n_found:
            uk = self.uniq_keys[: self.n_found]
            all_ids = np.arange(self.n_found, dtype=np.uint32)
            with np.errstate(over="ignore"):
                init_slots = ((uk * _FIB_HASH_MULT) >> shift).astype(np.intp)
            table[init_slots] = all_ids
            miss = table[init_slots] != all_ids
            if np.any(miss):
                rem = all_ids[miss]
                slots = (init_slots[miss] + 1) & mask
                while len(rem):
                    e_idx = np.flatnonzero(table[slots] == _EMPTY_SLOT)
                    if e_idx.size:
                        er = rem[e_idx]
                        es = slots[e_idx]
                        table[es] = er
                        won = table[es] == er
                        keep = np.ones(len(rem), dtype=np.bool_)
                        keep[e_idx[won]] = False
                        rem = rem[keep]
                        slots = (slots[keep] + 1) & mask
                    else:
                        slots = (slots + 1) & mask
        self.table = table
        self.cap = new_cap
        self.mask = mask
        self.shift = shift

    def insert_block(
        self,
        keys: np.ndarray,
        hi: np.ndarray,
        *,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Intern ``keys`` and verify matching ``hi``, returning ``uint32`` split IDs."""
        n = len(keys)
        if out is None:
            out = np.empty(n, dtype=np.uint32)
        pos = 0
        while pos < n:
            sub = min(n - pos, max(65_536, min(2_000_000, self.cap // 4)))
            if (self.n_found + sub) * 2 > self.cap:
                new_cap = self.cap
                while (self.n_found + sub) * 2 > new_cap:
                    new_cap <<= 1
                self._rehash(new_cap)

            ck = keys[pos : pos + sub]
            ch = hi[pos : pos + sub]
            out_slice = out[pos : pos + sub]
            with np.errstate(over="ignore"):
                slots = ((ck * _FIB_HASH_MULT) >> self.shift).astype(np.intp)

            table = self.table
            mask = self.mask

            # Pass-0 hit fast path when table already holds splits.
            if self.n_found:
                cur = table[slots]
                empty = cur == _EMPTY_SLOT
                safe_cur = np.where(empty, 0, cur)
                hit = (~empty) & (self.uniq_keys[safe_cur] == ck)
                if np.any(hit):
                    hit_sids = cur[hit]
                    if np.any(self.uniq_hi[hit_sids] != ch[hit]):
                        raise ValueError(
                            "rooted clade rows do not form binary trees"
                        )
                    out_slice[hit] = hit_sids
                    if np.all(hit):
                        pos += sub
                        continue
                    rem = np.flatnonzero(~hit).astype(np.uint32)
                    slots = (slots[rem] + (~empty[rem])) & mask
                else:
                    rem = np.arange(sub, dtype=np.uint32)
            else:
                rem = np.arange(sub, dtype=np.uint32)

            while len(rem):
                cur = table[slots]
                empty = cur == _EMPTY_SLOT
                e_idx = np.flatnonzero(empty)
                has_empty = e_idx.size > 0
                has_occ = e_idx.size < rem.size

                keep = np.ones(len(rem), dtype=np.bool_)
                advance = np.zeros(len(rem), dtype=np.bool_)

                if has_occ:
                    o_idx = np.flatnonzero(~empty)
                    o_rem = rem[o_idx]
                    o_sid = cur[o_idx]
                    matched = self.uniq_keys[o_sid] == ck[o_rem]
                    m_sub = np.flatnonzero(matched)
                    if m_sub.size:
                        m_idx = o_idx[m_sub]
                        m_rem = o_rem[m_sub]
                        m_sid = o_sid[m_sub]
                        if np.any(self.uniq_hi[m_sid] != ch[m_rem]):
                            raise ValueError(
                                "rooted clade rows do not form binary trees"
                            )
                        out_slice[m_rem] = m_sid
                        keep[m_idx] = False
                    if m_sub.size < o_idx.size:
                        advance[o_idx[~matched]] = True

                if has_empty:
                    e_rem = rem[e_idx]
                    e_slots = slots[e_idx]
                    table[e_slots] = e_rem
                    won = table[e_slots] == e_rem
                    w_idx = e_idx[won]
                    w_rem = e_rem[won]
                    w_slots = e_slots[won]
                    nw = len(w_rem)
                    if self.n_found + nw >= int(_EMPTY_SLOT):
                        raise ValueError(
                            "rooted facts support fewer than 2^32 - 1 observed splits"
                        )
                    self._ensure_uniq_cap(self.n_found + nw)
                    new_ids = np.arange(
                        self.n_found, self.n_found + nw, dtype=np.uint32
                    )
                    table[w_slots] = new_ids
                    self.uniq_keys[self.n_found : self.n_found + nw] = ck[w_rem]
                    self.uniq_hi[self.n_found : self.n_found + nw] = ch[w_rem]
                    out_slice[w_rem] = new_ids
                    self.n_found += nw
                    keep[w_idx] = False
                    # Empty-slot losers keep advance=False so the next iteration
                    # re-checks the newly filled slot (deduplicating same-chunk ties).

                rem = rem[keep]
                slots = (slots[keep] + advance[keep]) & mask

            pos += sub
        return out

    def to_split_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        uk = self.uniq_keys[: self.n_found]
        parents = (uk >> np.uint64(32)).astype(np.uint32)
        lo = (uk & np.uint64(0xFFFF_FFFF)).astype(np.uint32)
        hi = self.uniq_hi[: self.n_found]
        return parents, lo, hi

    def to_split_table(self) -> np.ndarray:
        parents, lo, hi = self.to_split_arrays()
        return np.column_stack([parents, lo, hi])


def _derive_block_arrays(
    columns: np.ndarray,
    lengths: np.ndarray,
    catalog: CladeCatalog,
    n_clades: int,
    node_heights_out: np.ndarray,
    root_heights_out: np.ndarray,
    *,
    singletons_prefix: bool = False,
    tls: threading.local | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one block's heights in-place and return ``(pair_keys, hi)``."""
    bt, width = columns.shape
    n_taxa = width // 2 + 1
    n_splits = n_taxa - 1
    n_int_tree = n_taxa - 2
    sentinel = bt * width
    cols = columns.ravel()

    # O(N) C++ bucket-sort internal clades by (tree, min_leaf) and in-bucket size.
    if singletons_prefix:
        starts = np.arange(bt, dtype=np.int32)[:, None] * width
        int_cols = columns[:, n_taxa:].ravel()
        int_first = catalog.first[int_cols]
        int_sizes = catalog.sizes[int_cols]
        tree_ids = np.repeat(np.arange(bt, dtype=np.int32), n_int_tree)
        g_first = int_first.astype(np.int32) + tree_ids * n_taxa
        int_pos = (
            np.arange(n_taxa, width, dtype=np.int32)[None, :] + starts
        ).ravel()
        sing_pos = (np.arange(n_taxa, dtype=np.int32)[None, :] + starts).ravel()
    else:
        sizes = catalog.sizes[cols]
        is_sing = sizes == 1
        sing_raw = np.flatnonzero(is_sing).astype(np.int32)
        if sing_raw.size != bt * n_taxa:
            raise ValueError("rooted clade rows do not form binary trees")
        sing_first = catalog.first[cols[sing_raw]].astype(np.int32)
        sing_tree = sing_raw // width
        sing_pos = np.full(bt * n_taxa, -1, dtype=np.int32)
        sing_pos[sing_tree * n_taxa + sing_first] = sing_raw
        if np.any(sing_pos < 0):
            raise ValueError("rooted clade rows do not form binary trees")
        int_pos = np.flatnonzero(~is_sing).astype(np.int32)
        int_cols = cols[int_pos]
        int_first = catalog.first[int_cols]
        int_sizes = sizes[int_pos]
        g_first = int_first.astype(np.int32) + (int_pos // width) * n_taxa

    if n_int_tree:
        if np.any(int_sizes < 2) or np.any(int_sizes >= n_taxa):
            raise ValueError("rooted clade rows do not form binary trees")
        csr = coo_matrix(
            (int_pos, (g_first, int_sizes.astype(np.int32, copy=False))),
            shape=(bt * n_taxa, n_taxa),
        ).tocsr()
        if csr.nnz != len(int_pos):
            raise ValueError("rooted clade rows do not form binary trees")
        indptr = csr.indptr
        b_pos = csr.data
        b_len = np.diff(indptr)
        has_int = b_len > 0

        run_last_pos = np.where(
            has_int, b_pos[np.maximum(indptr[1:] - 1, 0)], sing_pos
        ).reshape(bt, n_taxa)

        int_left_pos = np.empty_like(b_pos)
        int_left_pos[1:] = b_pos[:-1]
        int_left_pos[indptr[:-1][has_int]] = sing_pos[has_int]
    else:
        b_pos = np.empty(0, dtype=np.int32)
        int_left_pos = np.empty(0, dtype=np.int32)
        run_last_pos = sing_pos.reshape(bt, n_taxa)

    parent_pos = np.empty((bt, n_splits), dtype=np.int32)
    if n_int_tree:
        parent_pos[:, :-1] = b_pos.reshape(bt, n_int_tree)
    parent_pos[:, -1] = sentinel

    left_pos = np.empty((bt, n_splits), dtype=np.int32)
    if n_int_tree:
        left_pos[:, :-1] = int_left_pos.reshape(bt, n_int_tree)
    left_pos[:, -1] = run_last_pos[:, 0]

    parent_cols = np.empty((bt, n_splits), dtype=cols.dtype)
    if n_int_tree:
        parent_cols[:, :-1] = cols[parent_pos[:, :-1]]
    parent_cols[:, -1] = n_clades
    left_cols = cols[left_pos]

    cand_pos = run_last_pos[:, 1:]
    cand_cols = cols[cand_pos]

    # Reuse per-thread scratch buffers across blocks when ``tls`` is provided.
    if tls is not None:
        rc_cap = 1 << max(2, (n_splits * 4).bit_length())
        need_rc = bt * rc_cap
        rc_table_buf = getattr(tls, "rc_table", None)
        if rc_table_buf is None or rc_table_buf.size < need_rc:
            rc_table_buf = np.empty(need_rc, dtype=np.uint32)
            tls.rc_table = rc_table_buf
        lo_buf = getattr(tls, "left_of", None)
        if lo_buf is None or lo_buf.size < sentinel:
            lo_buf = np.empty(sentinel, dtype=np.int32)
            tls.left_of = lo_buf
        ro_buf = getattr(tls, "right_of", None)
        if ro_buf is None or ro_buf.size < sentinel:
            ro_buf = np.empty(sentinel, dtype=np.int32)
            tls.right_of = ro_buf
        d_buf = getattr(tls, "distances", None)
        if d_buf is None or d_buf.size < sentinel:
            d_buf = np.empty(sentinel, dtype=np.float64)
            tls.distances = d_buf
        left_of = lo_buf[:sentinel]
        right_of = ro_buf[:sentinel]
        distances = d_buf[:sentinel]
    else:
        rc_table_buf = None
        left_of = np.empty(sentinel, dtype=np.int32)
        right_of = np.empty(sentinel, dtype=np.int32)
        distances = np.empty(sentinel, dtype=np.float64)

    right_cols, right_pos = _lookup_tree_right_children(
        cand_cols,
        cand_pos,
        catalog.h_lo[cand_cols],
        catalog.h_hi[cand_cols],
        catalog.h_lo[parent_cols] ^ catalog.h_lo[left_cols],
        catalog.h_hi[parent_cols] ^ catalog.h_hi[left_cols],
        table_buf=rc_table_buf,
    )

    # Root-down BFS height accumulation in float64, rounded to float32 at the end.
    left_of.fill(-1)
    right_of.fill(-1)
    if n_int_tree:
        left_of[parent_pos[:, :-1]] = left_pos[:, :-1]
        right_of[parent_pos[:, :-1]] = right_pos[:, :-1]
    flat_lengths = lengths.ravel()
    distances.fill(np.nan)
    frontier = np.concatenate([left_pos[:, -1], right_pos[:, -1]])
    above = np.zeros(len(frontier), dtype=np.float64)
    visited = 0
    for _ in range(width):
        if not frontier.size:
            break
        here = above + flat_lengths[frontier]
        distances[frontier] = here
        visited += frontier.size
        lf = left_of[frontier]
        inner = lf >= 0
        if np.any(inner):
            h_in = here[inner]
            frontier = np.concatenate([lf[inner], right_of[frontier[inner]]])
            above = np.concatenate([h_in, h_in])
        else:
            break
    if visited != sentinel or np.isnan(distances).any():
        raise ValueError("rooted clade rows do not form binary trees")

    d2 = distances.reshape(bt, width)
    if singletons_prefix:
        root_distance = d2[:, :n_taxa].max(axis=1)
    else:
        root_distance = distances[sing_pos].reshape(bt, n_taxa).max(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        node_heights_out[:] = root_distance[:, None] - d2
        root_heights_out[:] = root_distance

    lo = np.minimum(left_cols, right_cols)
    hi = np.maximum(left_cols, right_cols)
    pair_keys = (parent_cols.astype(np.uint64) << np.uint64(32)) | lo.astype(
        np.uint64
    )
    return pair_keys.ravel(), hi.ravel()


def _check_split_arrays_invariants(
    catalog: CladeCatalog,
    parents: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    executor: ThreadPoolExecutor | None = None,
    n_workers: int = 1,
) -> None:
    """Verify every observed split in O(S) using size, 128-bit XOR, and min_leaf."""

    def _check_slice(sl: slice) -> None:
        ps = parents[sl]
        ls = left[sl]
        rs = right[sl]
        if np.any(ls >= rs):
            raise ValueError("rooted clade rows do not form binary trees")
        if np.any(catalog.sizes[ls] + catalog.sizes[rs] != catalog.sizes[ps]):
            raise ValueError("rooted clade rows do not form binary trees")
        if np.any((catalog.h_lo[ls] ^ catalog.h_lo[rs]) != catalog.h_lo[ps]) or np.any(
            (catalog.h_hi[ls] ^ catalog.h_hi[rs]) != catalog.h_hi[ps]
        ):
            raise ValueError("rooted clade rows do not form binary trees")
        if np.any(
            np.minimum(catalog.first[ls], catalog.first[rs]) != catalog.first[ps]
        ):
            raise ValueError("rooted clade rows do not form binary trees")

    n_splits = len(parents)
    if executor is None or n_workers <= 1 or n_splits < 65_536:
        _check_slice(slice(0, n_splits))
    else:
        chunk = max(1, (n_splits + n_workers - 1) // n_workers)
        slices = [
            slice(i, min(i + chunk, n_splits)) for i in range(0, n_splits, chunk)
        ]
        list(executor.map(_check_slice, slices))


def derive_rooted_facts(
    columns: np.ndarray,
    lengths: np.ndarray,
    n_clades: int,
    build_catalog: Callable[[ThreadPoolExecutor | None, int], CladeCatalog],
) -> DerivedRootedFacts:
    """Derive heights and deduplicated binary splits using a shared worker pool.

    Args:
        columns: ``uint32[n_trees, 2*n_taxa - 2]`` clade column matrix.
        lengths: ``float32[n_trees, 2*n_taxa - 2]`` branch lengths above each clade.
        n_clades: Number of non-root clades (root sentinel is ``n_clades``).
        build_catalog: Callable ``(executor, n_workers) -> CladeCatalog``
            supplied by the clade-representation adapter (packed bitsets or
            ``CladeRefTable``).
    """
    n_trees, width = columns.shape
    n_taxa = width // 2 + 1
    n_splits = n_taxa - 1
    if n_clades >= (1 << 32) - 1:
        raise ValueError("rooted facts support fewer than 2^32 - 1 clades")

    n_workers = _default_worker_count(n_trees * width, n_clades)
    step = max(1, _BLOCK_ENTRIES // width)
    blocks = [
        slice(start, min(start + step, n_trees))
        for start in range(0, n_trees, step)
    ]

    node_heights = np.empty((n_trees, width), dtype=np.float32)
    root_heights = np.empty(n_trees, dtype=np.float32)
    split_ids = np.empty((n_trees, n_splits), dtype=np.uint32)
    # Typical observed splits are ~1.1-1.5x n_clades; clamp to total tree splits.
    expected_splits = min(n_trees * n_splits, max(n_splits, int(n_clades * 1.25)))
    split_ht = _SplitHashTable(expected_splits)
    tls = threading.local()

    def _run_pipeline(
        executor: ThreadPoolExecutor | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        catalog = build_catalog(executor, n_workers)

        # Verify columns 0..n_taxa-1 really are the singleton tips 0..n_taxa-1
        # in taxon order before taking the prefix fast path (holds for v4
        # CladeRefTable; safely falls back on arbitrary column orderings).
        singletons_prefix = bool(
            n_clades >= n_taxa
            and np.all(catalog.sizes[:n_taxa] == 1)
            and np.all(
                catalog.first[:n_taxa]
                == np.arange(n_taxa, dtype=catalog.first.dtype)
            )
            and np.all(columns[:, :n_taxa] == np.arange(n_taxa, dtype=columns.dtype))
        )

        def _work(rows: slice) -> tuple[slice, np.ndarray, np.ndarray]:
            pk, hi = _derive_block_arrays(
                columns[rows],
                lengths[rows],
                catalog,
                n_clades,
                node_heights[rows],
                root_heights[rows],
                singletons_prefix=singletons_prefix,
                tls=tls,
            )
            return rows, pk, hi

        if executor is None or len(blocks) <= 1:
            for rows in blocks:
                _, pk, hi = _work(rows)
                split_ht.insert_block(pk, hi, out=split_ids[rows].ravel())
                split_ids[rows].sort(axis=1)
        else:
            # Bounded submission window caps peak intermediate memory.
            window = min(len(blocks), 2 * n_workers)
            it_blocks = iter(blocks)
            pending = [executor.submit(_work, next(it_blocks)) for _ in range(window)]
            sort_futs = []
            while pending:
                fut = pending.pop(0)
                rows, pk, hi = fut.result()
                try:
                    pending.append(executor.submit(_work, next(it_blocks)))
                except StopIteration:
                    pass
                split_ht.insert_block(pk, hi, out=split_ids[rows].ravel())
                del pk, hi
                sort_futs.append(executor.submit(split_ids[rows].sort, axis=1))
            for sf in sort_futs:
                sf.result()

        if not (
            np.all(np.isfinite(node_heights)) and np.all(np.isfinite(root_heights))
        ):
            raise ValueError("rooted facts need finite float32 heights")

        parents, lo_arr, hi_arr = split_ht.to_split_arrays()
        _check_split_arrays_invariants(
            catalog, parents, lo_arr, hi_arr, executor=executor, n_workers=n_workers
        )
        return parents, lo_arr, hi_arr

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            parents, lo_arr, hi_arr = _run_pipeline(ex)
    else:
        parents, lo_arr, hi_arr = _run_pipeline(None)

    del split_ht
    split_table = np.column_stack([parents, lo_arr, hi_arr])

    for arr in (node_heights, root_heights, split_ids, split_table):
        if arr.flags.writeable:
            arr.setflags(write=False)

    return DerivedRootedFacts(
        node_heights=node_heights,
        root_heights=root_heights,
        split_ids=split_ids,
        split_table=split_table,
    )
