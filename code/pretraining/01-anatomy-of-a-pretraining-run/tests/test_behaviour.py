"""What the chapter claims about its stages, on the generated crawl, without training: this is what CI checks."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from lab.chat import load_tokenizer
from lab.crawl import make_mini_crawl

STEPS = Path(__file__).resolve().parents[1] / "steps"
PAGE = (b'<!DOCTYPE html><html lang="en"><head><style>p{x:1}</style></head><body><nav><ul><li>Home</li></ul></nav>'
        b'<main><article><h1>Title</h1><p>Body text &amp; more.</p></article><aside>Related posts</aside></main>'
        b'<footer><p>All rights reserved.</p></footer></body></html>')


def load(step: str, stop="\npath = make_mini_crawl()"):
    """The functions of a step, without running its pipeline."""
    src = (STEPS / step).read_text(encoding="utf8").split(stop)[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)  # noqa: S102
    return module


@pytest.fixture(scope="module")
def records():
    return load("s02_fetch.py").read_warc(make_mini_crawl())


def test_reader_sees_every_record(records):
    pages = [r for r in records if r[1].startswith("HTTP/1.1 200") and "text/html" in r[1]]
    assert len(records) == 4279 and len(pages) == 3872


def test_extractor_keeps_the_article_and_drops_the_template():
    text = load("s07_decode.py").extract(PAGE)
    assert text == "Title\nBody text & more."
    whole = load("s13_bug.py").extract(PAGE)
    assert "All rights reserved." in whole and "Related posts" in whole and "Home" in whole


def test_surrogate_reaches_the_tokeniser_and_the_fix_stops_it():
    body = PAGE.replace(b"Body text", b"It\x92s text")
    tok = load_tokenizer()
    with pytest.raises(UnicodeEncodeError):
        tok.encode(load("s03_extract.py").extract(body))
    assert "�" in load("s07_decode.py").extract(body)
    tok.encode(load("s07_decode.py").extract(body))


def test_filter_and_dedup_counts(records):
    m = load("s07_decode.py")
    pages = [(u, b) for u, h, b in records if h.startswith("HTTP/1.1 200") and "text/html" in h]
    texts = [(u, m.extract(b)) for u, b in pages]
    kept = [(u, t) for u, t in texts if len(t) >= 500 and sum(c.isalpha() for c in t) / len(t) >= 0.6]
    assert len(kept) == 3418
    assert len({t for _, t in kept}) == 3196


def test_one_site_in_ten_is_held_out(records):
    held = load("s08_shards.py").held_out
    hosts = {u.split("/")[2] for u, _, _ in records if u}
    share = sum(held(f"https://{h}/") for h in hosts) / len(hosts)
    assert 0.05 < share < 0.15


def test_uint8_wraps_silently_with_astype():
    with pytest.raises(OverflowError):
        np.array([330], dtype=np.uint8)
    assert np.array([330]).astype(np.uint8).tolist() == [74]


def test_cost_table_and_the_training_floor():
    out = (STEPS.parent / "outputs" / "s15_cost.txt").read_text(encoding="utf8")
    seconds = [0.15, 0.15, 0.25, 0.01, 1.02, 0.14, 44.30, 6.81, 0.00]
    assert f"{sum(seconds[1:8]):.2f}" in out
    for i in range(6):
        assert sum(seconds[i:8]) >= seconds[6]


def test_first_loss_is_ln_vocabulary():
    assert round(math.log(528), 3) == 6.269
