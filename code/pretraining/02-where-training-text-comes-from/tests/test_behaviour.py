"""What the chapter claims about reading the crawl, its rules and its licences, without the slow sources: CI checks this."""
import ast
import gzip
import zlib
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
from lab.crawl import MENTION, allowed, make_mini_crawl

STEPS = Path(__file__).resolve().parents[1] / "steps"


def defs(step, *names):
    """The imports, constants and named functions of a step, without its pipeline."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_one_zlib_call_reads_one_member_and_gzip_reads_all():
    data = make_mini_crawl().read_bytes()
    assert zlib.decompress(data, 31).count(b"WARC/1.0") == 1
    assert gzip.decompress(data).count(b"WARC/1.0") == 4279


@pytest.mark.parametrize("path,rfc,stdlib", [("/a/p.html?session=1", False, True), ("/f/n.pdf", False, True),
                                             ("/f/n.pdf?x=1", True, True), ("/a/p.html", True, True)])
def test_robotparser_reads_wildcards_as_text(path, rfc, stdlib):
    robots = "User-agent: *\nDisallow: /*?session=\nDisallow: /*.pdf$\n"
    reader = RobotFileParser()
    reader.parse(robots.splitlines())
    url = "https://a.example" + path
    assert allowed(robots, "lab-crawler", url) is rfc and reader.can_fetch("lab-crawler", url) is stdlib


def test_cut_keeps_every_fifth_piece_apart():
    cut = defs("s07_sources.py", "cut")["cut"]
    assert cut([str(i) for i in range(11)]) == ("1\n\n2\n\n3\n\n4\n\n6\n\n7\n\n8\n\n9", "0\n\n5\n\n10")


def test_paragraph_extractor_keeps_the_footer():
    paragraphs = defs("s07_sources.py", "paragraphs")["paragraphs"]
    page = b"<main><p>Text &amp; more.</p></main><footer><p>All rights reserved.</p></footer>"
    assert paragraphs(page) == ["Text & more.", "All rights reserved."]


@pytest.fixture(scope="module")
def readers():
    from lab.crawl import LICENCES

    ns = defs("s13_licences.py", "by_mention", "by_tag", "by_tag_and_footer")
    ns["NAMES"] = {url: name for name, url in LICENCES.items()}  # the functions' globals are ns itself
    return ns


def test_a_mention_is_not_a_grant(readers):
    page = f"<p>{MENTION}</p><footer><p>All rights reserved.</p></footer>"
    assert readers["by_mention"](page) == "Creative Commons"
    assert readers["by_tag_and_footer"](page) == "all rights reserved"


def test_a_tag_and_a_footer_that_disagree_give_no_licence(readers):
    tag = '<link rel="license" href="https://creativecommons.org/licenses/by/4.0/">'
    assert readers["by_tag"](tag + "<p>All rights reserved.</p>") == "CC BY 4.0"
    assert readers["by_tag_and_footer"](tag + "<p>All rights reserved.</p>") is None
    assert readers["by_tag_and_footer"]("<p>Text on this site is available under CC BY-SA 4.0.</p>") == "CC BY-SA 4.0"


def test_spdx_pattern_reads_whole_expressions():
    spdx = defs("s12_spdx.py", "SPDX")["SPDX"]
    text = b"/* SPDX-License-Identifier: GPL-2.0-only OR BSD-3-Clause */\n# SPDX-License-Identifier: MIT\n"
    assert spdx.findall(text) == [b"GPL-2.0-only OR BSD-3-Clause", b"MIT"]
