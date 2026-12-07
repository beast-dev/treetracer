"""File ingest round-trip: parse → DB → byte-offset re-read.

``process_nexus_trees_streaming`` reads a NEXUS file, stores per-tree
byte offsets in a ``TreeManagerPandas``, and registers the
preamble + translate map for later export. The consensus tree export, the LnP
trace, and several other features depend on this lossless. Bytes-on-
disk semantics make this fragile around CRLF line endings (handled by
the ``.gitattributes *.trees binary`` declaration in this repo) and
text/binary mode mismatches — both worth pinning.
"""

from __future__ import annotations

import pytest

from treetracer.db.tree_manager import TreeManagerPandas
from treetracer.db.process_trees import process_nexus_trees_streaming


@pytest.fixture(scope="module")
def db_with_fixture(trees_path):
    """Fresh DB populated by streaming the 100-tree fixture."""
    db = TreeManagerPandas()
    process_nexus_trees_streaming(str(trees_path), db, file_source="test.trees")
    db.flush()
    return db


@pytest.mark.integration
def test_streaming_loads_expected_tree_count(db_with_fixture):
    assert len(db_with_fixture._trees) == 100


@pytest.mark.integration
def test_translate_map_present_and_well_formed(db_with_fixture):
    tmap = db_with_fixture.get_translate_map("test.trees")
    assert tmap is not None
    # Keys are integer-as-string, values are taxon labels. We don't
    # care which taxa exactly — just that the map round-tripped.
    assert len(tmap) > 0
    for k, v in tmap.items():
        assert k.isdigit(), f"non-integer key: {k!r}"
        assert isinstance(v, str) and v, f"empty value for {k!r}"


def test_streaming_normalizes_quoted_translate_values(tmp_path):
    """NEXUS quote syntax must not become part of stored taxon names."""
    trees_path = tmp_path / "quoted-translate.trees"
    trees_path.write_text(
        "#NEXUS\n"
        "Begin trees;\n"
        "    Translate\n"
        "        1 'taxa_1',\n"
        "        2 'taxon with spaces',\n"
        "        3 'O''Brien',\n"
        '        4 "double ""quote"" taxon"\n'
        "    ;\n"
        "tree TREE1 = [&R] ((1:1,2:1):1,(3:1,4:1):1):0;\n"
        "End;\n",
        encoding="utf-8",
    )

    db = TreeManagerPandas()
    process_nexus_trees_streaming(
        str(trees_path), db, file_source="quoted-translate.trees"
    )

    assert db.get_translate_map("quoted-translate.trees") == {
        "1": "taxa_1",
        "2": "taxon with spaces",
        "3": "O'Brien",
        "4": 'double "quote" taxon',
    }


def test_no_translate_fallback_ignores_treeannotator_annotations(tmp_path):
    """Metadata delimiters in square brackets are not taxon delimiters."""
    trees_path = tmp_path / "treeannotator.trees"
    trees_path.write_text(
        "#NEXUS\n"
        "Begin trees;\n"
        "tree TREE1 = [&R] "
        "((taxa_1[&rate=0.003,rate_95%_HPD={0.001,0.005}]:0.1,"
        "taxa_2[&rate=0.004,note=(not_a_tip,also_not_a_tip)]:0.1)"
        "[&height_mean=2.0,height_95%_HPD={1.5,2.5},posterior=0.9]:0.2,"
        "taxa_3[&rate=0.002,rate_range={0.001,0.003}]:0.3)"
        "[&height_mean=3.0,posterior=1.0];\n"
        "End;\n",
        encoding="utf-8",
    )

    db = TreeManagerPandas()
    process_nexus_trees_streaming(
        str(trees_path), db, file_source="treeannotator.trees"
    )

    assert db.get_translate_map("treeannotator.trees") == {
        "taxa_1": "taxa_1",
        "taxa_2": "taxa_2",
        "taxa_3": "taxa_3",
    }


def test_no_translate_fallback_normalizes_quoted_tip_values(tmp_path):
    """Quoted tip labels without a Translate block keep raw keys and unquoted taxon values."""
    trees_path = tmp_path / "quoted-notranslate.trees"
    trees_path.write_text(
        "#NEXUS\n"
        "begin trees;\n"
        "\ttree tree_1 = [&R] ('EB|A|2014-03-27':0.1,('EB|B|?|2014-03-28':0.2,'EB|C|2014-03-29':0.3):0.4);\n"
        "End;\n",
        encoding="utf-8",
    )

    db = TreeManagerPandas()
    process_nexus_trees_streaming(
        str(trees_path), db, file_source="quoted-notranslate.trees"
    )

    assert db.get_translate_map("quoted-notranslate.trees") == {
        "'EB|A|2014-03-27'": "EB|A|2014-03-27",
        "'EB|B|?|2014-03-28'": "EB|B|?|2014-03-28",
        "'EB|C|2014-03-29'": "EB|C|2014-03-29",
    }


def test_no_translate_fallback_preserves_quoted_tips_with_delimiters(tmp_path):
    """Quoted tip labels containing spaces, commas, or escaped quotes stay intact."""
    trees_path = tmp_path / "quoted-delim-notranslate.trees"
    trees_path.write_text(
        "#NEXUS\n"
        "Begin trees;\n"
        "  tree tree_1 = [&R] "
        "('taxon with spaces':0.1,('A,B':0.2,('O''Brien':0.3,\"C (1)\":0.4):0.5):0.6);\n"
        "End;\n",
        encoding="utf-8",
    )

    db = TreeManagerPandas()
    process_nexus_trees_streaming(
        str(trees_path), db, file_source="quoted-delim-notranslate.trees"
    )

    assert db.get_translate_map("quoted-delim-notranslate.trees") == {
        "'taxon with spaces'": "taxon with spaces",
        "'A,B'": "A,B",
        "'O''Brien'": "O'Brien",
        '"C (1)"': "C (1)",
    }


@pytest.mark.integration
def test_byte_offset_read_matches_source_line(db_with_fixture, trees_path):
    """For a random tree row, the bytes at (offset, offset+length) in
    the source file must match the newick that ``_read_newick``
    returns."""
    df = db_with_fixture._trees
    # Pick a couple of rows from different positions.
    for idx in (0, 50, 99):
        row = df.iloc[idx]
        # Read through the DB API.
        from_db = db_with_fixture._read_newick(
            row["file_source"], int(row["line_offset"]), int(row["line_length"]),
        )
        if isinstance(from_db, bytes):
            from_db = from_db.decode("utf-8")
        # Read the same byte range directly from disk.
        with open(trees_path, "rb") as f:
            f.seek(int(row["line_offset"]))
            from_disk = f.read(int(row["line_length"])).decode("utf-8")
        assert from_db == from_disk, (
            f"row {idx} '{row['name']}': DB read disagrees with on-disk bytes"
        )


@pytest.mark.integration
def test_metadata_traces_yield_lnP(db_with_fixture):
    """The Diagnostics LnP trace pulls ``lnP`` (or ``posterior`` /
    ``joint``) per tree from the metadata dict. The fixture has
    ``lnP=...`` on every tree, so the trace builder should return it
    as one of the available fields."""
    from treetracer.db.tree_service import TreeService
    svc = TreeService.__new__(TreeService)
    svc.db_manager = db_with_fixture
    traces = svc.get_metadata_traces(file_sources=["test.trees"])
    assert "lnP" in traces or "joint" in traces or "posterior" in traces, (
        f"expected an lnP-style field; got {list(traces.keys())}"
    )
    # Pick whichever exists and check it has the right length.
    for key in ("lnP", "joint", "posterior"):
        if key in traces:
            assert len(traces[key]) == 100, (
                f"{key} trace has {len(traces[key])} rows, expected 100"
            )
            assert traces[key]["value"].notna().all(), \
                f"{key} trace has NaN values"
            break


@pytest.mark.integration
def test_preamble_captured(db_with_fixture):
    """The byte-exact preamble (taxa block + translate) is stored on
    the manager so consensus tree export can reuse it verbatim."""
    preamble = db_with_fixture._source_preambles.get("test.trees")
    assert preamble is not None
    assert isinstance(preamble, (bytes, bytearray))
    # Preamble has the #NEXUS header + the translate block, but
    # stops before the first 'tree '.
    assert b"#NEXUS" in preamble
    assert b"Translate" in preamble or b"translate" in preamble
    assert b"tree " not in preamble


def test_plain_newick_streaming_defaults_unrooted_and_roundtrips(tmp_path):
    """Plain Newick lines without [&R]/[&U] load as unrooted with defaulted=True."""
    trees_path = tmp_path / "plain.trees"
    trees_path.write_bytes(
        b"\xef\xbb\xbf"
        b"((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);\r\n"
        b"\r\n"
        b"  ((A:0.2,C:0.1):0.4,(B:0.3,D:0.5):0.6);\n"
    )

    db = TreeManagerPandas()
    count = process_nexus_trees_streaming(
        str(trees_path), db, file_source="plain.trees"
    )

    assert count == 2
    assert db.get_source_rooted("plain.trees") is False
    assert db.is_source_rooting_defaulted("plain.trees") is True
    assert db._source_preambles.get("plain.trees") == b""
    assert db.get_translate_map("plain.trees") == {
        "A": "A", "B": "B", "C": "C", "D": "D",
    }

    trees = db.get_trees({"file_source": "plain.trees"})
    assert [t["name"] for t in trees] == ["plain/tree_1", "plain/tree_2"]
    assert trees[0]["newick"] == "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);"
    assert trees[1]["newick"] == "((A:0.2,C:0.1):0.4,(B:0.3,D:0.5):0.6);"


def test_plain_newick_respects_leading_rooting_flags(tmp_path):
    """Leading [&R] / [&U] on plain Newick lines sets rooting without defaulting."""
    rooted_path = tmp_path / "rooted_nwk.trees"
    rooted_path.write_text(
        "[&R] ((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);\n"
        "[&R] ((A:0.2,C:0.1):0.4,(B:0.3,D:0.5):0.6);\n",
        encoding="utf-8",
    )
    unrooted_path = tmp_path / "unrooted_nwk.trees"
    unrooted_path.write_text(
        "[&U] ((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);\n",
        encoding="utf-8",
    )

    db = TreeManagerPandas()
    assert process_nexus_trees_streaming(str(rooted_path), db, "rooted_nwk.trees") == 2
    assert db.get_source_rooted("rooted_nwk.trees") is True
    assert db.is_source_rooting_defaulted("rooted_nwk.trees") is False

    assert process_nexus_trees_streaming(str(unrooted_path), db, "unrooted_nwk.trees") == 1
    assert db.get_source_rooted("unrooted_nwk.trees") is False
    assert db.is_source_rooting_defaulted("unrooted_nwk.trees") is False


def test_load_nexus_file_fails_cleanly_on_zero_trees(tmp_path):
    """A file with no NEXUS or Newick trees returns success=False and leaves no stale source."""
    from treetracer.db.tree_service import TreeService

    empty_path = tmp_path / "empty.trees"
    empty_path.write_text("#NEXUS\nBegin taxa;\nEnd;\n", encoding="utf-8")

    svc = TreeService.__new__(TreeService)
    svc.db_manager = TreeManagerPandas()
    res = svc.load_nexus_file(str(empty_path), file_source="empty.trees")

    assert res["success"] is False
    assert res["trees_loaded"] == 0
    assert "empty.trees" not in svc.db_manager._source_files


def test_plain_newick_nexus_wrapping_and_midpoint_rooting():
    """Plain Newick lines wrap cleanly into valid NEXUS lines for export and MCC."""
    from treetracer.callbacks.treespace import _rewrite_tree_line
    from treetracer.consensus_tree._canonical_remap import _ensure_nexus_tree_line
    from treetracer.consensus_tree._subprocess_worker import _midpoint_root_tree_line

    raw = "(A:0.1,(B:0.1,(C:0.1,D:1.0):0.1):0.1);\n"
    wrapped = _ensure_nexus_tree_line(raw, "plain/tree_1")
    assert wrapped == "tree tree_1 = (A:0.1,(B:0.1,(C:0.1,D:1.0):0.1):0.1);\n"
    # Existing NEXUS lines pass through untouched.
    assert _ensure_nexus_tree_line(wrapped, "ignored") == wrapped

    rooted = _midpoint_root_tree_line(wrapped)
    assert rooted.startswith("tree tree_1 = [&R] ")

    rewritten = _rewrite_tree_line(raw, "run1_tree_1", {})
    assert rewritten == "tree run1_tree_1 = (A:0.1,(B:0.1,(C:0.1,D:1.0):0.1):0.1);\n"


def test_sidebar_notifies_to_add_rooted_flag_on_defaulted_file(tmp_path, monkeypatch):
    """Loading a flag-less plain Newick file surfaces a yellow notification mentioning [&R]."""
    from dash import Dash
    import dash_mantine_components as dmc
    from treetracer.callbacks import sidebar
    from treetracer.db.tree_service import TreeService

    plain_path = tmp_path / "plain_no_flag.trees"
    plain_path.write_text(
        "((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);\n",
        encoding="utf-8",
    )

    svc = TreeService.__new__(TreeService)
    svc.db_manager = TreeManagerPandas()

    captured = {}

    def fake_callback(*args, **kwargs):
        def decorator(fn):
            captured[fn.__name__] = fn
            return fn
        return decorator

    monkeypatch.setattr(sidebar, "callback", fake_callback)
    monkeypatch.setattr(sidebar, "clientside_callback", lambda *a, **kw: None)
    monkeypatch.setattr(sidebar, "_open_file_dialog", lambda: [str(plain_path)])
    monkeypatch.setattr(sidebar, "get_tree_service", lambda: svc)

    sidebar.register_sidebar_callbacks()
    summaries, _, _, _, notif, overlay = captured["handle_trees_load"](1, {})

    assert overlay is False
    assert summaries["plain_no_flag.trees"]["is_rooted"] is False
    assert isinstance(notif, dmc.Notification)
    assert notif.color == "yellow"
    assert "[&R]" in notif.message
    assert "unrooted" in notif.message.lower()


def test_streaming_emits_concise_summary_log_without_batch_spam(tmp_path, monkeypatch):
    """Multi-batch loading emits one summary INFO line instead of per-batch spam."""
    from treetracer.db import process_trees

    logs: list[tuple[str, str]] = []
    monkeypatch.setattr(
        process_trees, "add_log", lambda msg, level="INFO": logs.append((level, msg))
    )

    nexus_path = tmp_path / "five.trees"
    nexus_path.write_text(
        "#NEXUS\n"
        "Begin trees;\n"
        "    Translate\n"
        "        1 A,\n"
        "        2 B,\n"
        "        3 C\n"
        "    ;\n"
        + "".join(f"tree t{i} = [&R] ((1:1,2:1):1,3:2);\n" for i in range(5))
        + "End;\n",
        encoding="utf-8",
    )
    db = TreeManagerPandas()
    process_nexus_trees_streaming(
        str(nexus_path), db, file_source="five.trees", batch_size=2, transaction_size=4
    )

    assert len(logs) == 1
    level, msg = logs[0]
    assert level == "INFO"
    assert "NEXUS" in msg
    assert "5 trees" in msg
    assert "3 taxa (Translate block)" in msg
    assert "ROOTED (5R / 0U / 0 none)" in msg

    # Flagless plain Newick emits one WARNING (no doubled prefix) + one INFO summary.
    logs.clear()
    plain_path = tmp_path / "plain.trees"
    plain_path.write_text(
        "((A:1,B:1):1,C:2);\n((A:1,C:1):1,B:2);\n",
        encoding="utf-8",
    )
    process_nexus_trees_streaming(
        str(plain_path), db, file_source="plain.trees", batch_size=1, transaction_size=1
    )

    assert [lvl for lvl, _ in logs] == ["WARNING", "INFO"]
    assert logs[0][1] == (
        "No [&R] or [&U] rooting flag found in plain.trees; "
        "loaded as unrooted. Add [&R] to tree lines if these trees are rooted."
    )
    assert "plain Newick" in logs[1][1]
    assert "2 trees" in logs[1][1]
    assert "3 taxa (from first tree)" in logs[1][1]
    assert "UNROOTED (0R / 0U / 2 none)" in logs[1][1]
