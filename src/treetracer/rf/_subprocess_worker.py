"""RF compute worker — runs in a subprocess, not a thread.

Why subprocess: RapidTrees' RF-and-sparse-snapshot endpoints hold the GIL
during their iterator-consumption phase (reading newick
strings out of a Python iterator one at a time). For thousands of trees
that's a few seconds of contiguous GIL ownership, which is enough for
macOS to show the spinning-beach-ball watchdog on the main GUI thread.

Threads can't fix that — they share the GIL. So we re-invoke the app's
own launcher in "worker mode" via ``TREETRACER_WORKER_MODE=compute_rf``,
which short-circuits in ``__init__.py`` before any GUI imports and
ultimately calls ``compute_rf_worker_entry`` below.

Architecture note: this function INTENTIONALLY does not import the
parent's in-memory tree DB. The parent passes pre-collected metadata
(byte offsets into the original ``.trees`` files, translate maps, etc.)
and we do the disk reads ourselves. That keeps the parent's prep work
to ~50 ms of pandas slicing, well below the macOS beach-ball threshold.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_rf_worker_entry(
    *,
    tree_descriptors: List[Dict[str, Any]],
    source_file_paths: Dict[str, str],
    translate_maps: Dict[str, Dict[str, str]],
    save_path: str,
    rf_name: str,
    is_rooted: bool = True,
    progress_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full RF pipeline inside a subprocess.

    Args:
        tree_descriptors: per-tree metadata in MCMC iteration order. Each
            entry has keys ``name`` (full ``group_name/tree_name``),
            ``newick_offset``, ``newick_length``, ``file_source``,
            ``group_name``.
        source_file_paths: ``file_source`` → absolute path of the
            original ``.trees`` file on disk. We re-open these and
            seek + read each newick.
        translate_maps: ``file_source`` → NEXUS translate map dict
            (or ``None`` if the file had no Translate block).
        save_path: where ``compute_rf`` writes the uint16 RF matrix
            (a corresponding ``_snapshots.npz`` is written by its side).
        rf_name: human-readable label (only used in return value for
            the caller's bookkeeping).
        is_rooted: whether the input trees are rooted. Passes through
            to RapidTrees' ``rooted=`` argument:
              * True  → sparse columns are rooted clades
                (subtree-from-root identity).
              * False → sparse columns are bipartitions
                (split-induced unordered pairs of taxon sets).
            Defaults to True for backward compatibility with the
            previous always-rooted behaviour.

    Returns a dict finalized by the managed job wrapper; the central
    reconciler later delivers only its small terminal payload to the browser.
    """
    t0 = time.time()

    # Checkpoint logging into the shared worker log
    # (``treetracer._worker_log``) so a hung RF compute can be
    # diagnosed by reading one file — see that module's docstring.
    from .._worker_log import log as wlog
    wlog(
        f"compute_rf_worker_entry: n_trees={len(tree_descriptors)}, "
        f"n_source_files={len(source_file_paths)}, "
        f"is_rooted={is_rooted}, save_path={save_path!r}"
    )

    # ── Stream newicks lazily from the original .trees files ───────────
    # Mirrors ``TreeManagerPandas._read_newick`` (open binary, seek, read,
    # decode UTF-8) while yielding one tree at a time into rapidtrees instead
    # of holding every decoded newick string in Python RAM simultaneously.
    names = [desc["name"] for desc in tree_descriptors]

    def _iter_newicks():
        file_handles: Dict[str, Any] = {}
        total_bytes = 0
        try:
            wlog(f"opening {len(source_file_paths)} source .trees files")
            for fs, path in source_file_paths.items():
                wlog(f"  opening source file: {path!r}")
                file_handles[fs] = open(path, "rb")

            wlog(f"streaming {len(tree_descriptors)} newicks from disk")
            for desc in tree_descriptors:
                fh = file_handles[desc["file_source"]]
                fh.seek(desc["newick_offset"])
                newick = fh.read(desc["newick_length"]).decode("utf-8")
                total_bytes += len(newick)
                yield newick
            wlog(f"finished streaming newicks; total bytes={total_bytes}")
        finally:
            for fh in file_handles.values():
                try:
                    fh.close()
                except OSError:
                    pass

    # ── Convert per-source translate maps into the (list, indices) shape
    # rapidtrees expects ───────────────────────────────────────────────
    wlog("building translate-map lookup tables")
    file_to_map_idx: Dict[str, int] = {}
    map_list: List[Dict[str, str]] = []
    for fname, tmap in translate_maps.items():
        if tmap is not None:
            file_to_map_idx[fname] = len(map_list)
            map_list.append(tmap)
    map_indices = [
        file_to_map_idx.get(d["file_source"], 0) for d in tree_descriptors
    ]

    # ── File breakdown / groups-per-file for the parent's registry entry
    file_breakdown: Dict[str, int] = {}
    groups_per_file: Dict[str, set] = {}
    for d in tree_descriptors:
        fs = d["file_source"]
        gn = d["group_name"]
        file_breakdown[fs] = file_breakdown.get(fs, 0) + 1
        groups_per_file.setdefault(fs, set()).add(gn)
    groups_per_file_sorted = {k: sorted(v) for k, v in groups_per_file.items()}

    # ── Run rapidtrees (this is the actual compute that we wanted to
    # isolate from the parent process's GIL) ───────────────────────────
    wlog("importing rapidtrees wrapper (._worker.compute_rf)")
    from ._worker import compute_rf

    # ── Progress reporting (optional) ──────────────────────────────────
    # When ``progress_path`` is set, share a ``ProgressCounter`` with the
    # rayon workers via the new rapidtrees 0.6 API, and run a daemon
    # thread that mirrors the counter state into a small JSON sidecar
    # file. The parent's central reconciler samples it every 250ms to drive a
    # progress bar — no IPC changes needed.
    counter = None
    stop_event: Optional[threading.Event] = None
    writer: Optional[threading.Thread] = None
    stage_progress = None
    if progress_path:
        import rapidtrees
        counter = rapidtrees.ProgressCounter()
        stop_event = threading.Event()
        # Allocate continuous 0..1 bar budgets: rooted runs reserve 60-95% for
        # rooted-facts derivation and 95-100% for disk saves; unrooted 0-95% + 95-100%.
        rf_end = 0.60 if is_rooted else 0.95
        pp = Path(progress_path)

        def _writer_loop():
            while not stop_event.is_set():
                val = counter.value()
                tot = counter.total()
                raw_frac = (val / tot) if tot > 0 else 0.0
                frac = min(max(raw_frac, 0.0), 1.0) * rf_end
                try:
                    pp.write_text(json.dumps({
                        "value": val,
                        "total": tot,
                        "fraction": frac,
                        "phase": "computing",
                    }), encoding="utf-8")
                except OSError:
                    # Transient disk hiccup — try again next tick.
                    pass
                if stop_event.wait(0.1):
                    break

        writer = threading.Thread(
            target=_writer_loop, daemon=True, name="rf-progress-writer",
        )
        writer.start()
        wlog(f"progress writer started for {progress_path!r}")

        write_lock = threading.Lock()
        rf_writer_stopped = False
        last_write = 0.0
        last_stage: tuple[str, str] | None = None
        last_fraction = 0.0

        def stage_progress(fraction: float, phase: str, label: str) -> None:
            nonlocal rf_writer_stopped, last_write, last_stage, last_fraction
            with write_lock:
                if not rf_writer_stopped:
                    stop_event.set()
                    writer.join(timeout=1.0)
                    rf_writer_stopped = True
                now = time.monotonic()
                key = (phase, label)
                if key == last_stage and now - last_write < 0.1:
                    return
                last_stage = key
                last_write = now
                clamped = max(last_fraction, min(max(float(fraction), 0.0), 1.0))
                last_fraction = clamped
                try:
                    pp.write_text(
                        json.dumps({
                            "fraction": clamped,
                            "phase": phase,
                            "label": label,
                        }),
                        encoding="utf-8",
                    )
                except OSError:
                    pass

    wlog(
        f"calling compute_rf: n_trees={len(names)}, "
        f"n_translate_maps={len(map_list)}, is_rooted={is_rooted}, "
        f"progress={'on' if counter is not None else 'off'}"
    )
    compute_t0 = time.time()
    newick_stream = _iter_newicks()
    try:
        rf_kwargs = {"is_rooted": is_rooted, "progress": counter}
        if stage_progress is not None:
            rf_kwargs["stage_progress"] = stage_progress
        result_names, compute_elapsed, rf_details = compute_rf(
            names, newick_stream, map_list, map_indices, save_path,
            **rf_kwargs,
        )
    finally:
        newick_stream.close()
        if stop_event is not None:
            stop_event.set()
        if writer is not None:
            writer.join(timeout=1.0)
        if progress_path:
            try:
                Path(progress_path).unlink()
            except OSError:
                pass
            wlog("progress writer stopped, sidecar file removed")
    wlog(
        f"compute_rf returned in {time.time() - compute_t0:.3f}s "
        f"(rapidtrees-reported elapsed={compute_elapsed:.3f}s)"
    )

    return {
        "result_names": list(result_names),
        "compute_elapsed": compute_elapsed,
        "total_elapsed": time.time() - t0,
        "file_breakdown": file_breakdown,
        "groups_per_file": groups_per_file_sorted,
        "rf_name": rf_name,
        **rf_details,
    }
