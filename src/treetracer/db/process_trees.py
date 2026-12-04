"""Nexus file parser that records byte offsets instead of copying newick strings.

Opens the file in binary mode and tracks the exact byte position of each newick
string. Only the offset and length are passed to the tree manager -- the
newick text is never held in Python memory beyond the current line.

Also captures the NEXUS preamble (taxa block, Translate section) and parses
the Translate mapping for later export.
"""

import re
import time
import os
from typing import Tuple, Dict, Any

from ..logger import add_log


def _strip_outer_quotes(label: str) -> str:
    """Decode one balanced quoted NEXUS label.

    NEXUS quotes delimit a label and are not part of its taxon name. A doubled
    delimiter inside the quoted value represents one literal quote. Leave
    unquoted and malformed values unchanged so a stray quote is not silently
    hidden during taxa validation.
    """
    if len(label) >= 2 and label[0] == label[-1] and label[0] in ("'", '"'):
        quote = label[0]
        return label[1:-1].replace(quote + quote, quote)
    return label


def parse_tree_line_metadata(left_part: str) -> Tuple[str, Dict[str, Any]]:
    """Parse tree line to extract name and metadata from square brackets.

    Extracts tree name and parses Beast/MrBayes style annotations from
    square brackets into structured JSON key-value pairs.

    Args:
        left_part: The part before ' = ' in tree line

    Returns:
        Tuple of (tree_name, metadata_dict)
    """
    bracket_pattern = r'\[([^\]]+)\]'
    brackets = re.findall(bracket_pattern, left_part)
    clean_part = re.sub(bracket_pattern, '', left_part).strip()
    parts = clean_part.split()
    tree_name = parts[0] if parts else ""

    metadata_dict = {}
    for bracket_content in brackets:
        if bracket_content.startswith('&'):
            content = bracket_content[1:]
            pairs = content.split(',')
            for pair in pairs:
                pair = pair.strip()
                if '=' in pair:
                    key, value = pair.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    try:
                        if '.' in value or 'e' in value.lower():
                            metadata_dict[key] = float(value)
                        else:
                            metadata_dict[key] = int(value)
                    except ValueError:
                        metadata_dict[key] = value
                else:
                    if pair == 'R':
                        metadata_dict['rooted'] = True
                    elif pair == 'U':
                        metadata_dict['rooted'] = False
                    else:
                        metadata_dict[pair] = True
        else:
            metadata_dict['bracket_content'] = bracket_content

    return tree_name, metadata_dict


def _parse_translate_block(preamble_text: str) -> Dict[str, str]:
    """Parse the Translate section from preamble text.

    Extracts the number-to-taxon-name mapping from lines like:
        1 TaxonName,
        2 AnotherTaxon,
        ...
        89 LastTaxon

    Args:
        preamble_text: Decoded preamble string

    Returns:
        Dict mapping number strings to taxon names (e.g. {'1': 'TaxonA', '2': 'TaxonB'})
    """
    translate_map = {}

    # Find the Translate block
    translate_match = re.search(r'Translate\s*\n(.*?)\n\s*;', preamble_text,
                                re.DOTALL | re.IGNORECASE)
    if not translate_match:
        return translate_map

    translate_body = translate_match.group(1)
    for line in translate_body.split('\n'):
        line = line.strip().rstrip(',')
        if not line:
            continue
        # Split on first whitespace: "1 TaxonName"
        parts = line.split(None, 1)
        if len(parts) == 2:
            translate_map[parts[0]] = _strip_outer_quotes(parts[1])

    return translate_map


def _extract_tip_labels(newick: str) -> set:
    """Extract tip (leaf) labels from a newick string.

    Tips appear after '(' or ',' and before ':', ',', ')', or '['.
    Internal node labels (after ')') are excluded by this pattern. Square-
    bracket comments are consumed as whole matches so commas and parentheses
    in TreeAnnotator/BEAST annotations cannot be mistaken for tip delimiters.
    """
    matches = re.findall(
        r'\[[^\]]*\]|(?<=[(,])\s*([^\s():,\[\]]+)',
        newick,
    )
    return {label for label in matches if label}


def _is_plain_newick_line(stripped: bytes) -> bool:
    """Return True if *stripped* starts with '(' or '[...]' block(s) before '('."""
    if not stripped:
        return False
    i = 0
    n = len(stripped)
    while i < n and stripped[i] == ord('['):
        end = stripped.find(b']', i + 1)
        if end < 0:
            return False
        i = end + 1
        while i < n and stripped[i] in b' \t':
            i += 1
    return i < n and stripped[i] == ord('(')


def process_nexus_trees_streaming(nexus_file: str, db_manager, file_source: str,
                                  batch_size: int = 200, transaction_size: int = 1000) -> int:
    """Stream a nexus file, storing newick byte offsets instead of strings.

    Reads the file in binary mode to track precise byte positions. For each
    tree line, records where the newick string starts and how long it is in
    the original file. Only metadata and offsets are sent to the tree manager.

    Also captures the preamble (everything before the first tree line) and
    parses the Translate mapping, storing both in the tree manager.

    Args:
        nexus_file: Path to the nexus file
        db_manager: A TreeManagerPandas instance
        file_source: Identifier for this file
        batch_size: Trees per insert batch (default: 200)
        transaction_size: Trees per transaction commit (default: 1000)

    Returns:
        Total number of trees inserted
    """
    add_log("Streaming trees (offset mode) directly to database...")

    # Register the source file so db_manager can read newicks back later
    db_manager.register_source_file(file_source, nexus_file)

    tree_count = 0
    batch_data = []
    total_inserted = 0
    trees_in_current_transaction = 0
    # Per-file rooting accumulator. We inspect each tree's leading
    # ``[&R]`` / ``[&U]`` flag (BEAST/MrBayes/RevBayes convention)
    # and finalise one value per file at the end of the loop:
    #   - Any tree has ``[&R]`` (and none have ``[&U]``)  → rooted
    #   - Any tree has ``[&U]`` (and none have ``[&R]``)  → unrooted
    #   - Mixed ``[&R]`` and ``[&U]`` flags within a file → rooted + warn
    #   - No tree had any flag at all                     → UNROOTED + warn
    #     (NEXUS standard's default; BEAST/MrBayes both write ``[&R]``
    #      explicitly when they mean rooted, so a totally flag-less
    #      file is much more likely RevBayes/empirical-tree-sample
    #      output where the topology is treated as unrooted.)
    file_rooted_counts = {True: 0, False: 0, None: 0}
    preamble_captured = False
    preamble_chunks = []
    preamble_bytes = b''
    translate_map = {}
    is_plain_newick = False
    saw_nonempty_preamble = False

    start_time = time.time()
    base_filename = os.path.splitext(file_source)[0]

    db_manager.get_connection().execute("BEGIN TRANSACTION")

    # Binary mode for precise byte offset tracking
    byte_pos = 0
    with open(nexus_file, 'rb') as f:
        while True:
            line_start = byte_pos
            raw_line = f.readline()
            if not raw_line:
                break
            byte_pos += len(raw_line)

            lstripped = raw_line.lstrip()
            if line_start == 0 and lstripped.startswith(b'\xef\xbb\xbf'):
                lstripped = lstripped[3:]
            stripped = lstripped.rstrip()

            if not preamble_captured:
                if stripped[:5].lower() == b'tree ':
                    preamble_captured = True
                    preamble_bytes = b''.join(preamble_chunks)
                    preamble_chunks.clear()
                    preamble_text = preamble_bytes.decode('utf-8', errors='replace')
                    translate_map = _parse_translate_block(preamble_text)
                    if hasattr(db_manager, 'set_source_preamble'):
                        db_manager.set_source_preamble(
                            file_source, preamble_bytes, translate_map
                        )
                    add_log(f"Captured preamble ({len(preamble_bytes)} bytes, "
                          f"{len(translate_map)} taxa in Translate)")
                elif not saw_nonempty_preamble and _is_plain_newick_line(stripped):
                    is_plain_newick = True
                    preamble_captured = True
                    preamble_chunks.clear()
                    preamble_bytes = b''
                    translate_map = {}
                    if hasattr(db_manager, 'set_source_preamble'):
                        db_manager.set_source_preamble(file_source, b'', {})
                    add_log(f"Detected plain Newick format for {file_source!r}")
                else:
                    if stripped:
                        saw_nonempty_preamble = True
                    preamble_chunks.append(raw_line)
                    continue

            if is_plain_newick:
                if not _is_plain_newick_line(stripped):
                    continue
                tree_name = f"tree_{tree_count + 1}"
                metadata_dict = {}
                newick_start_in_stripped = 0
                newick_bytes = stripped
                newick_length = len(newick_bytes)
            else:
                if stripped[:5].lower() != b'tree ':
                    continue

                eq_pos = stripped.find(b' = ')
                if eq_pos <= 0:
                    continue

                # Decode only the small left part for metadata parsing
                left_part = stripped[5:eq_pos].decode('utf-8', errors='replace')
                tree_name, metadata_dict = parse_tree_line_metadata(left_part)
                if not tree_name:
                    tree_name = f"tree_{tree_count + 1}"

                # Calculate newick byte offset and length in the original file
                newick_start_in_stripped = eq_pos + 3
                newick_bytes = stripped[newick_start_in_stripped:]
                newick_length = len(newick_bytes)

            # Detect rooting from the newick's leading bytes. BEAST and
            # MrBayes/RevBayes both place ``[&R]`` / ``[&U]`` immediately
            # after the ``=`` (or at the start of a plain Newick line).
            _peek = newick_bytes.lstrip()[:4].upper()
            if _peek == b'[&R]':
                tree_rooted = True
            elif _peek == b'[&U]':
                tree_rooted = False
            else:
                # Fall back to whatever (if anything) the left-side
                # metadata parser inferred.
                tree_rooted = metadata_dict.get('rooted')
            if tree_rooted is True:
                file_rooted_counts[True] += 1
            elif tree_rooted is False:
                file_rooted_counts[False] += 1
            else:
                file_rooted_counts[None] += 1

            # Fallback: if no Translate block, extract taxa from first tree.
            # Keep raw Newick tokens as keys (RapidTrees looks up verbatim
            # leaf tokens) and strip outer NEXUS quotes on values so taxon
            # names match files that declare a Translate block.
            if tree_count == 0 and not translate_map:
                newick_str = newick_bytes.decode('utf-8', errors='replace').rstrip(';')
                tips = _extract_tip_labels(newick_str)
                translate_map = {
                    name: _strip_outer_quotes(name) for name in sorted(tips)
                }
                if hasattr(db_manager, 'set_source_preamble'):
                    db_manager.set_source_preamble(
                        file_source, preamble_bytes, translate_map
                    )
                add_log(f"No Translate block; extracted {len(translate_map)} taxa from first tree")

            leading_ws = len(raw_line) - len(lstripped)
            newick_offset = line_start + leading_ws + newick_start_in_stripped

            # Full tree line offset and length (for verbatim export)
            line_offset = line_start
            line_length = len(raw_line)

            group_name = base_filename
            metadata_for_db = metadata_dict if metadata_dict else {}

            batch_data.append((
                tree_name, newick_offset, newick_length,
                line_offset, line_length,
                file_source, group_name, metadata_for_db
            ))
            tree_count += 1

            if len(batch_data) >= batch_size:
                batch_start = time.time()
                inserted = db_manager.insert_trees_batch_raw(batch_data)
                batch_time = time.time() - batch_start

                total_inserted += inserted
                trees_in_current_transaction += inserted
                batch_data = []

                add_log(f"Inserted batch of {inserted} trees in {batch_time:.2f}s (total: {total_inserted})")

                if trees_in_current_transaction >= transaction_size:
                    commit_start = time.time()
                    db_manager.get_connection().execute("COMMIT")
                    commit_time = time.time() - commit_start
                    add_log(f"Committed transaction ({trees_in_current_transaction} trees in {commit_time:.2f}s)")
                    trees_in_current_transaction = 0
                    db_manager.get_connection().execute("BEGIN TRANSACTION")

    # Insert remaining
    if batch_data:
        batch_start = time.time()
        inserted = db_manager.insert_trees_batch_raw(batch_data)
        batch_time = time.time() - batch_start
        total_inserted += inserted
        trees_in_current_transaction += inserted
        add_log(f"Final batch of {inserted} trees in {batch_time:.2f}s")

    if trees_in_current_transaction > 0:
        db_manager.get_connection().execute("COMMIT")
        add_log(f"Final commit ({trees_in_current_transaction} trees)")

    # Flush pending rows
    if hasattr(db_manager, 'flush'):
        db_manager.flush()

    total_time = time.time() - start_time
    add_log(f"Streaming complete: {total_inserted} trees in {total_time:.2f}s")

    if total_inserted == 0:
        return 0

    # Finalise the file's rooting convention. See ``file_rooted_counts``
    # initialisation above for the decision table.
    n_rooted = file_rooted_counts[True]
    n_unrooted = file_rooted_counts[False]
    n_unknown = file_rooted_counts[None]
    rooting_defaulted = False
    if n_rooted and n_unrooted:
        # Within-file inconsistency. Pick rooted (BEAST convention)
        # but flag loudly so the user can investigate.
        add_log(
            f"WARNING: {file_source!r} mixes rooted ({n_rooted}) and unrooted "
            f"({n_unrooted}) trees. Treating the file as rooted.", "WARNING",
        )
        file_rooted = True
    elif n_rooted and not n_unrooted:
        # Any explicit [&R] → rooted, even if some trees lack the flag.
        file_rooted = True
    elif n_unrooted and not n_rooted:
        # Any explicit [&U] → unrooted.
        file_rooted = False
    else:
        # No tree had any flag at all. Default to unrooted and signal
        # callers to notify the user to add [&R] if trees are rooted.
        add_log(
            f"WARNING: {file_source!r} has no [&R] or [&U] flag on any tree. "
            "Treating as UNROOTED. Add `[&R]` to the tree "
            "lines if these trees are meant to be rooted.", "WARNING",
        )
        file_rooted = False
        rooting_defaulted = True
    if hasattr(db_manager, 'set_source_rooted'):
        db_manager.set_source_rooted(file_source, file_rooted, defaulted=rooting_defaulted)
    add_log(
        f"Detected rooting for {file_source!r}: "
        f"{'rooted' if file_rooted else 'unrooted'} "
        f"(flags: {n_rooted}R / {n_unrooted}U / {n_unknown} none)"
    )

    return total_inserted
