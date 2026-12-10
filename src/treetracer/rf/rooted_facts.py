"""MrHIPSTR's rooted facts, derived in NumPy from RapidTrees' rooted CSR rows.

``pairwise_rf_with_snapshots_from_newick_iter(rooted=True, lengths=True)`` returns which clades each tree holds and the branch length above each. A rooted tree is fixed by its clades, so the parent/child splits and node heights MrHIPSTR needs follow from those rows without reparsing the source Newicks or asking RapidTrees for anything MrHIPSTR-specific.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING

import numpy as np

from ._rooted_facts_engine import (
    CladeCatalog,
    derive_rooted_facts,
    zobrist_weights,
)

if TYPE_CHECKING:
    from .sparse_snapshots import SparseSnapshot


ROOTED_FACTS_FORMAT_VERSION = 3
_NPZ_KEYS = frozenset(
    {
        "rooted_facts_format_version",
        "rooted_facts_tree_names",
        "rooted_facts_leaf_names",
        "rooted_facts_n_clades",
        "rooted_facts_root_column",
        "rooted_facts_nodes_per_tree",
        "rooted_facts_splits_per_tree",
        "rooted_facts_n_observed_splits",
        "rooted_facts_packed_clades",
        "rooted_facts_clade_columns",
        "rooted_facts_node_heights",
        "rooted_facts_root_heights",
        "rooted_facts_split_ids",
        "rooted_facts_split_table",
    }
)


@dataclass(frozen=True, slots=True)
class RootedFactsSnapshot:
    """Version-3 rooted facts aligned to RapidTrees clade columns.

    ``packed_clades`` keeps the compact little-bit-order encoding returned by
    RapidTrees. The implicit all-taxa root is not a packed clade and is instead
    represented by ``root_column == n_clades`` in ``split_table``. Node and
    root heights remain compact read-only ``float32`` arrays; consensus
    aggregation promotes individual values into ``float64`` accumulators.
    """

    tree_names: tuple[str, ...]
    leaf_names: tuple[str, ...]
    n_clades: int
    packed_clades: np.ndarray
    root_column: int
    nodes_per_tree: int
    splits_per_tree: int
    n_observed_splits: int
    clade_columns: np.ndarray
    node_heights: np.ndarray
    root_heights: np.ndarray
    split_ids: np.ndarray
    split_table: np.ndarray

    @property
    def n_trees(self) -> int:
        return len(self.tree_names)

    @property
    def n_taxa(self) -> int:
        return len(self.leaf_names)


# Target byte size for each temporary (chunk_rows, n_bytes) uint64 LUT gather.
_PACKED_LUT_CHUNK_BYTES = 2 << 20


def _catalog_from_packed_clades(
    packed_clades: np.ndarray,
    n_taxa: int,
    *,
    executor: ThreadPoolExecutor | None = None,
    n_workers: int = 1,
    on_progress: Callable[[float], None] | None = None,
) -> CladeCatalog:
    """Build a :class:`CladeCatalog` from bit-packed clade rows in L2-sized chunks."""
    n_clades, n_bytes = packed_clades.shape
    byte_bits = np.unpackbits(
        np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
    ).astype(bool)
    lowest_bit = np.argmax(byte_bits, axis=1).astype(np.uint32)

    w_lo_raw, w_hi_raw = zobrist_weights(n_taxa)

    def _byte_lut(w_raw: np.ndarray) -> np.ndarray:
        padded = np.zeros(8 * n_bytes, dtype=np.uint64)
        padded[:n_taxa] = w_raw
        return np.bitwise_xor.reduce(
            np.where(byte_bits[None], padded.reshape(n_bytes, 1, 8), np.uint64(0)),
            axis=2,
        )

    # byte_lut[j, v] is the XOR of taxon weights set in byte value v at position j.
    lut_lo = _byte_lut(w_lo_raw)
    lut_hi = _byte_lut(w_hi_raw)

    sizes = np.empty(n_clades + 1, dtype=np.uint32)
    first = np.empty(n_clades + 1, dtype=np.uint32)
    h_lo = np.empty(n_clades + 1, dtype=np.uint64)
    h_hi = np.empty(n_clades + 1, dtype=np.uint64)
    sizes[n_clades] = n_taxa
    first[n_clades] = 0
    h_lo[n_clades] = np.bitwise_xor.reduce(w_lo_raw)
    h_hi[n_clades] = np.bitwise_xor.reduce(w_hi_raw)

    col_idx = np.arange(n_bytes, dtype=np.intp)
    chunk_rows = max(
        1, min(16_384, _PACKED_LUT_CHUNK_BYTES // max(1, n_bytes * 8))
    )

    done_rows = 0
    progress_lock = threading.Lock() if on_progress is not None else None

    def _fill_range(bounds: tuple[int, int]) -> None:
        nonlocal done_rows
        r_start, r_end = bounds
        for r0 in range(r_start, r_end, chunk_rows):
            r1 = min(r0 + chunk_rows, r_end)
            chunk = packed_clades[r0:r1]
            sizes[r0:r1] = np.bitwise_count(chunk).sum(axis=1, dtype=np.uint32)
            fb = np.argmax(chunk != 0, axis=1)
            first[r0:r1] = (
                (8 * fb).astype(np.uint32)
                + lowest_bit[chunk[np.arange(r1 - r0), fb]]
            )
            np.bitwise_xor.reduce(lut_lo[col_idx, chunk], axis=1, out=h_lo[r0:r1])
            np.bitwise_xor.reduce(lut_hi[col_idx, chunk], axis=1, out=h_hi[r0:r1])
            if on_progress is not None and progress_lock is not None and n_clades:
                with progress_lock:
                    done_rows += r1 - r0
                    on_progress(done_rows / n_clades)

    if executor is None or n_workers <= 1 or n_clades < 8_192:
        _fill_range((0, n_clades))
    else:
        span = (n_clades + n_workers - 1) // n_workers
        ranges = [
            (s, min(s + span, n_clades)) for s in range(0, n_clades, span)
        ]
        list(executor.map(_fill_range, ranges))

    return CladeCatalog(sizes=sizes, first=first, h_lo=h_lo, h_hi=h_hi)


def rooted_facts_from_sparse(
    sparse: SparseSnapshot,
    *,
    progress: Callable[[float, str], None] | None = None,
) -> RootedFactsSnapshot:
    """Derive MrHIPSTR's rooted facts from rooted CSR rows that carry branch lengths.

    Every tree must be strictly binary, which a rooted row shows by holding
    exactly ``2L - 2`` clades. Delegates tree reconstruction, height BFS,
    streaming split interning, and invariant verification to
    :func:`~treetracer.rf._rooted_facts_engine.derive_rooted_facts`.

    Heights follow the convention of the RapidTrees rooted-facts prototype and
    of TreeTracer's source-tree reader:

    ```text
    root_height = max(root-to-tip distance)
    node_height = root_height - root-to-node distance
    ```

    Root distances are summed in ``float64`` from the root down, one addition
    per edge, and the heights rounded to ``float32``.

    Raises:
        ValueError: If the rows are unrooted or carry no lengths, a tree is not
            strictly binary, or a height is not a finite ``float32``. The caller
            keeps the plain sparse snapshot in that case.
    """
    if not sparse.rooted or sparse.lengths is None:
        raise ValueError("rooted facts need rooted clade rows with branch lengths")
    n_trees, n_taxa, n_clades = sparse.n_trees, sparse.n_taxa, sparse.n_clades
    width = 2 * n_taxa - 2
    n_splits = n_taxa - 1
    if np.any(np.diff(sparse.row_offsets) != width):
        raise ValueError(
            f"rooted facts need strictly binary trees, with {width} clades for {n_taxa} taxa"
        )
    columns = sparse.column_indices.reshape(n_trees, width)
    lengths = sparse.lengths.reshape(n_trees, width)
    cat_progress = (
        (lambda frac: progress(0.35 * frac, "Building clade catalog…"))
        if progress is not None
        else None
    )
    derived = derive_rooted_facts(
        columns,
        lengths,
        n_clades,
        lambda executor, n_workers: _catalog_from_packed_clades(
            sparse.packed_clades,
            n_taxa,
            executor=executor,
            n_workers=n_workers,
            on_progress=cat_progress,
        ),
        progress=progress,
    )
    if columns.flags.writeable:
        columns.setflags(write=False)

    return RootedFactsSnapshot(
        tree_names=sparse.tree_names,
        leaf_names=sparse.leaf_names,
        n_clades=n_clades,
        packed_clades=sparse.packed_clades,
        root_column=n_clades,
        nodes_per_tree=width,
        splits_per_tree=n_splits,
        n_observed_splits=len(derived.split_table),
        clade_columns=columns,
        node_heights=derived.node_heights,
        root_heights=derived.root_heights,
        split_ids=derived.split_ids,
        split_table=derived.split_table,
    )


def rooted_facts_npz_payload(
    rooted_facts: RootedFactsSnapshot,
) -> dict[str, np.ndarray]:
    """Return non-object arrays suitable for addition to a snapshot ``.npz``."""
    if not isinstance(rooted_facts, RootedFactsSnapshot):
        raise TypeError("rooted_facts must be a RootedFactsSnapshot")
    return {
        "rooted_facts_format_version": np.asarray(
            ROOTED_FACTS_FORMAT_VERSION,
            dtype=np.uint8,
        ),
        "rooted_facts_tree_names": np.asarray(rooted_facts.tree_names),
        "rooted_facts_leaf_names": np.asarray(rooted_facts.leaf_names),
        "rooted_facts_n_clades": np.asarray(
            rooted_facts.n_clades,
            dtype=np.uint64,
        ),
        "rooted_facts_root_column": np.asarray(
            rooted_facts.root_column,
            dtype=np.uint64,
        ),
        "rooted_facts_nodes_per_tree": np.asarray(
            rooted_facts.nodes_per_tree,
            dtype=np.uint64,
        ),
        "rooted_facts_splits_per_tree": np.asarray(
            rooted_facts.splits_per_tree,
            dtype=np.uint64,
        ),
        "rooted_facts_n_observed_splits": np.asarray(
            rooted_facts.n_observed_splits,
            dtype=np.uint64,
        ),
        "rooted_facts_packed_clades": rooted_facts.packed_clades,
        "rooted_facts_clade_columns": rooted_facts.clade_columns,
        "rooted_facts_node_heights": rooted_facts.node_heights,
        "rooted_facts_root_heights": rooted_facts.root_heights,
        "rooted_facts_split_ids": rooted_facts.split_ids,
        "rooted_facts_split_table": rooted_facts.split_table,
    }


def snapshot_has_rooted_facts(snapshot: object) -> bool:
    """Return whether a persisted snapshot advertises rooted-facts arrays."""
    files = getattr(snapshot, "files", None)
    if files is None:
        keys = getattr(snapshot, "keys", None)
        if keys is None:
            return False
        files = keys()
    return "rooted_facts_format_version" in files


def _npz_scalar(snapshot: object, key: str) -> int:
    value = np.asarray(snapshot[key])
    if value.shape != () or value.dtype.kind not in "iu":
        raise ValueError(f"persisted {key!r} must be an integer scalar")
    result = int(value)
    if result < 0:
        raise ValueError(f"persisted {key!r} must be non-negative")
    return result


def _npz_array(
    snapshot: object,
    key: str,
    *,
    dtype: np.dtype,
    shape: tuple[int, ...],
) -> np.ndarray:
    value = np.asarray(snapshot[key])
    if value.dtype != dtype:
        raise TypeError(
            f"persisted {key!r} has dtype {value.dtype}; expected {dtype}"
        )
    if value.shape != shape:
        raise ValueError(
            f"persisted {key!r} has shape {value.shape}; expected {shape}"
        )
    if not value.flags.c_contiguous:
        value = np.ascontiguousarray(value)
    value.setflags(write=False)
    return value


def rooted_facts_from_npz(snapshot: object) -> RootedFactsSnapshot:
    """Load a validated rooted-facts sidecar from an open NumPy snapshot.

    The loader deliberately requires the format marker and every companion
    array. A partially written sidecar is an error rather than a reason to
    silently fall back to reparsing source trees.
    """
    files = getattr(snapshot, "files", None)
    if files is None:
        keys = getattr(snapshot, "keys", None)
        if keys is None:
            raise TypeError("snapshot must expose .files or .keys()")
        files = keys()
    missing = _NPZ_KEYS.difference(files)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"persisted rooted facts are missing: {missing_list}")

    format_version = _npz_scalar(snapshot, "rooted_facts_format_version")
    if format_version != ROOTED_FACTS_FORMAT_VERSION:
        raise ValueError(
            "unsupported persisted rooted-facts format version "
            f"{format_version}; expected {ROOTED_FACTS_FORMAT_VERSION}"
        )
    tree_names_array = np.asarray(snapshot["rooted_facts_tree_names"])
    leaf_names_array = np.asarray(snapshot["rooted_facts_leaf_names"])
    if tree_names_array.ndim != 1 or tree_names_array.dtype.kind not in "US":
        raise ValueError("persisted rooted-facts tree names must be text")
    if leaf_names_array.ndim != 1 or leaf_names_array.dtype.kind not in "US":
        raise ValueError("persisted rooted-facts leaf names must be text")
    tree_names = tuple(str(value) for value in tree_names_array)
    leaf_names = tuple(str(value) for value in leaf_names_array)
    if len(tree_names) < 2 or len(leaf_names) < 2:
        raise ValueError("persisted rooted facts require two trees and two taxa")

    n_clades = _npz_scalar(snapshot, "rooted_facts_n_clades")
    root_column = _npz_scalar(snapshot, "rooted_facts_root_column")
    nodes_per_tree = _npz_scalar(snapshot, "rooted_facts_nodes_per_tree")
    splits_per_tree = _npz_scalar(snapshot, "rooted_facts_splits_per_tree")
    n_observed_splits = _npz_scalar(
        snapshot,
        "rooted_facts_n_observed_splits",
    )
    expected_nodes = 2 * len(leaf_names) - 2
    expected_splits = len(leaf_names) - 1
    if n_clades <= 0 or root_column != n_clades:
        raise ValueError("persisted rooted facts have an invalid root column")
    if nodes_per_tree != expected_nodes or splits_per_tree != expected_splits:
        raise ValueError("persisted rooted-facts widths disagree with leaf names")
    if n_observed_splits <= 0:
        raise ValueError("persisted rooted facts contain no observed splits")

    n_trees = len(tree_names)
    packed_clades = _npz_array(
        snapshot,
        "rooted_facts_packed_clades",
        dtype=np.dtype(np.uint8),
        shape=(n_clades, (len(leaf_names) + 7) // 8),
    )
    clade_columns = _npz_array(
        snapshot,
        "rooted_facts_clade_columns",
        dtype=np.dtype(np.uint32),
        shape=(n_trees, nodes_per_tree),
    )
    node_heights = _npz_array(
        snapshot,
        "rooted_facts_node_heights",
        dtype=np.dtype(np.float32),
        shape=(n_trees, nodes_per_tree),
    )
    root_heights = _npz_array(
        snapshot,
        "rooted_facts_root_heights",
        dtype=np.dtype(np.float32),
        shape=(n_trees,),
    )
    split_ids = _npz_array(
        snapshot,
        "rooted_facts_split_ids",
        dtype=np.dtype(np.uint32),
        shape=(n_trees, splits_per_tree),
    )
    split_table = _npz_array(
        snapshot,
        "rooted_facts_split_table",
        dtype=np.dtype(np.uint32),
        shape=(n_observed_splits, 3),
    )

    if np.any(clade_columns >= n_clades) or (
        nodes_per_tree > 1
        and np.any(clade_columns[:, 1:] <= clade_columns[:, :-1])
    ):
        raise ValueError("persisted rooted-facts clade rows are invalid")
    if not np.all(np.isfinite(node_heights)) or not np.all(
        np.isfinite(root_heights)
    ):
        raise ValueError("persisted rooted-facts heights must be finite")
    if np.any(split_ids >= n_observed_splits) or (
        splits_per_tree > 1
        and np.any(split_ids[:, 1:] <= split_ids[:, :-1])
    ):
        raise ValueError("persisted rooted-facts split-ID rows are invalid")
    if (
        np.any(split_table[:, 0] > root_column)
        or np.any(split_table[:, 1] >= root_column)
        or np.any(split_table[:, 2] >= root_column)
        or np.any(split_table[:, 1] >= split_table[:, 2])
    ):
        raise ValueError("persisted rooted-facts split table is invalid")

    remainder = len(leaf_names) % 8
    if remainder:
        padding_mask = np.uint8(0xFF ^ ((1 << remainder) - 1))
        if np.any(packed_clades[:, -1] & padding_mask):
            raise ValueError("persisted packed clades have nonzero padding bits")

    return RootedFactsSnapshot(
        tree_names=tree_names,
        leaf_names=leaf_names,
        n_clades=n_clades,
        packed_clades=packed_clades,
        root_column=root_column,
        nodes_per_tree=nodes_per_tree,
        splits_per_tree=splits_per_tree,
        n_observed_splits=n_observed_splits,
        clade_columns=clade_columns,
        node_heights=node_heights,
        root_heights=root_heights,
        split_ids=split_ids,
        split_table=split_table,
    )
