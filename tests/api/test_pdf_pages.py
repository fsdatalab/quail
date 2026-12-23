"""AI.PDF_PAGES: each page of the PDFs in a binary column, as a PNG."""

import struct

import pyarrow as pa
import pytest
from helpers.oracle import Oracle, oracle_executor
from helpers.pdfs import pdf
from helpers.sessions import CONFIG, TOKENIZER

import quail
from quail.api.context import SessionContext

FILES = pa.table({
    "id": ["f1", "f2", "f3"],
    "year": [2025, 2024, 2025],
    "pdf": pa.array([pdf("Lease from March 2025.", "Rent is $2,400 a month."),
                     pdf("Invoice for two chairs."),
                     None], pa.binary()),
})


@pytest.fixture()
def context():
    with quail.Session(CONFIG, tokenizer=TOKENIZER) as session:
        oracle = Oracle()
        oracle.catalog = session.catalog
        context = SessionContext(
            session, physical_executor=oracle_executor(oracle))
        context.register(
            "files", quail.DocumentProvider.from_table(FILES, id_col="id"))
        yield context


def _png_size(image: bytes) -> tuple[int, int]:
    """Return the width and height of an 8-bit RGB PNG, from its header."""
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    assert image[12:16] == b"IHDR"
    width, height, depth, color = struct.unpack(">IIBB", image[16:26])
    assert (depth, color) == (8, 2)
    return width, height


def test_an_unnest_returns_one_row_for_each_page(context):
    table = context.sql(
        "SELECT p.id AS file, p.u['page'] AS page, p.u['image'] AS image "
        "FROM (SELECT f.id, UNNEST(AI.PDF_PAGES(f.pdf)) AS u FROM files f) p "
        "ORDER BY file, page")
    # f3, a NULL PDF, has no page
    assert table.column("file").to_pylist() == ["f1", "f1", "f2"]
    assert table.column("page").to_pylist() == [1, 2, 1]
    # a US Letter page, 612 by 792 points, at the default longest_edge
    assert [_png_size(image) for image in table.column("image").to_pylist()] == [
        (1184, 1536)] * 3


def test_a_longest_edge_that_is_not_a_multiple_of_32_is_refused(context):
    with pytest.raises(RuntimeError, match="multiple of 32 from 32 to 8192 pixels, "
                                           "not 1000"):
        context.sql("SELECT AI.PDF_PAGES(f.pdf, 1000) FROM files f")
    with pytest.raises(RuntimeError, match="longest_edge as an integer literal"):
        context.sql("SELECT AI.PDF_PAGES(f.pdf, f.year) FROM files f")


def test_pages_of_text_are_refused(context):
    with pytest.raises(RuntimeError, match="reads a binary column of PDFs, not Utf8"):
        context.sql("SELECT AI.PDF_PAGES(f.id) FROM files f")


def test_a_page_range_clips_at_the_end_and_rejects_reversed_bounds(context):
    three = pa.table({"id": ["f1"], "pdf": pa.array(
        [pdf("Page one.", "Page two.", "Page three.")], pa.binary())})
    context.register("three", quail.DocumentProvider.from_table(three, id_col="id"))
    pages = lambda sql: context.sql(sql).column("page").to_pylist()  # noqa: E731
    assert pages("SELECT UNNEST(AI.PDF_PAGES(t.pdf, 256, 2, 3))['page'] AS page "
                 "FROM three t") == [2, 3]
    # a last page past the end reads to the end, and no last page as well
    assert pages("SELECT UNNEST(AI.PDF_PAGES(t.pdf, 256, 3, 9))['page'] AS page "
                 "FROM three t") == [3]
    assert pages("SELECT UNNEST(AI.PDF_PAGES(t.pdf, 256, 2))['page'] AS page "
                 "FROM three t") == [2, 3]
    with pytest.raises(RuntimeError, match="no earlier than its first page"):
        context.sql("SELECT AI.PDF_PAGES(f.pdf, 256, 3, 2) FROM files f")
