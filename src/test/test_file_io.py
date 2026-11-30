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
