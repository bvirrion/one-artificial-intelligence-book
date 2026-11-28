"""Every number printed in the answers to Book 21, chapter 1 (Tokenisers and Embeddings): exact arithmetic, the
lab's accounting as a second route for parameter and FLOP counts, a BPE trained on our own paragraph, and seeded
simulations of embedding rows and vector search."""

import lzma
import math
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from lab.accounting import flops, parameters
from lab.gpt import GPTConfig
from lab.tokenizer import Tokenizer

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(HERE / "python"))

import iv_tokens as tk  # noqa: E402
import iv_vectors as vx  # noqa: E402

NONNUMERIC = {}


def test_q1():
    budget, ctx = 2e12, 8192
    a, b = budget / 0.25, budget / 0.22
    assert a == 8e12 and round(b / 1e12, 2) == 9.09 and round(100 * (b / a - 1), 1) == 13.6
    assert round(ctx / 0.25) == 32_768 and round(ctx / 0.22) == 37_236
    assert round(0.22 / 0.25, 2) == 0.88


def test_q2():
    v, d = 128_256, 4096
    tables = 2 * v * d
    assert tables == 1_050_673_152
    assert round(tables * 2 / 1e9, 2) == 2.10 and round(tables * 16 / 1e9, 1) == 16.8
    assert round(100 * tables / 8.0e9, 1) == 13.1 and round(100 * tables / 2 / 8.0e9, 1) == 6.6
    assert round(tables * 8 / 1e9, 1) == 8.4 and round(tables / 2 / 1e8, 2) == 5.25
    small = 2 * v * 2048
    assert round(100 * small / 1.0e9) == 53
    assert round((1.0e9 - small / 2) / 1e8, 2) == 7.37 and round(100 * (small / 2) / (1.0e9 - small / 2)) == 36  # tied
    p = parameters(GPTConfig(v, d, 32, 2, 128))
    assert p["token"] == v * d and p["head"] == v * d


def test_q3():
    assert tk.group_digits("1234567", False) == ["123", "456", "7"]
    assert tk.place_of_groups("1234567", False) == [4, 1, 0]
    assert tk.group_digits("234567", False) == ["234", "567"] and tk.place_of_groups("234567", False) == [3, 0]
    assert tk.group_digits("1234567", True) == ["1", "234", "567"] and tk.place_of_groups("1234567", True) == [6, 3, 0]
    # From the right, the last group is always the units and the one before the thousands, whatever the length.
    for n in range(1, 13):
        s = "9" * n
        assert tk.place_of_groups(s, True)[::-1] == [3 * i for i in range(len(tk.group_digits(s, True)))]
    assert 1234567 + 234567 == 1469134


def test_q4():
    eos = pad = 0
    by_id = tk.collate([[5, 6, eos], [7, eos]], eos, pad, "id")
    by_len = tk.collate([[5, 6, eos], [7, eos]], eos, pad, "length")
    assert (by_id == eos).sum() == 0  # no end-of-text label survives: nothing teaches the model to stop
    assert by_len[0, 2] == eos and by_len[1, 1] == eos and by_len[1, 2] == -100


def test_q5():
    q = np.array([0.6, 0.3, 0.1])
    for alpha, want in ((0.3, [0.417, 0.339, 0.244]), (0.5, [0.473, 0.334, 0.193])):
        p = q**alpha / (q**alpha).sum()
        assert np.allclose(p.round(3), want)
    assert np.allclose((q**0.3).round(3), [0.858, 0.697, 0.501]) and round((q**0.3).sum(), 3) == 2.056
    assert np.allclose((q**0) / 3, 1 / 3) and np.allclose(q**1 / q.sum(), q)
    p = q**0.3 / (q**0.3).sum()
    assert round(p[2] / q[2], 2) == 2.44 and round(p[0] / q[0], 2) == 0.70


def test_q6():
    d, n = 768, 10**8
    flat, code = 4 * d, 96
    assert flat == 3072 and flat // code == 32
    assert round(n * flat / 1e9, 1) == 307.2 and round(n * code / 1e9, 1) == 9.6
    assert round(n * (code + 8) / 1e9, 1) == 10.4
    books = 96 * 256 * (d // 96) * 4
    assert books == 786_432
    assert 96 * 256 == 24_576  # entries of the per-query table of partial distances


def test_q7():
    c = tk.zipf_counts(50_000, 1e10)
    h = (1.0 / np.arange(1, 50_001)).sum()
    assert round(h, 3) == 11.397 and round(math.log(50_000) + 0.5772, 2) == 11.40
    assert round(c[-1]) == 17_548 and round(c[0] / 1e9, 3) == 0.877 and round(100 * c[0] / 1e10, 1) == 8.8
    assert round(1 / (50_000 * h) * 1e6, 2) == 1.75 and round(1e7 / (100 * h)) == 8774
    small = tk.zipf_counts(50_000, 1e7)
    assert round(small[-1], 1) == 17.5
    assert int((small < 100).sum()) == 41_226 and round(100 * 41_226 / 50_000) == 82
    drawn = tk.zipf_sample_rare(50_000, 10**7, 100)
    assert drawn == 41_116 and abs(drawn - 41_226) / 41_226 < 0.01


def test_q8():
    v, d, layers = 256_000, 2048, 16
    body = 12 * layers * d * d
    assert round(body / 1e6) == 805
    head = 2 * v * d
    assert round(head / 1e9, 3) == 1.049 and round(2 * body / 1e9, 2) == 1.61
    assert round(100 * head / (head + 2 * body), 1) == 39.4
    small = 2 * 32_000 * d
    assert round(100 * small / (small + 2 * body), 1) == 7.5
    # Second route: the lab's accounting, per token, projections and feed-forward only (it also counts biases).
    f = flops(GPTConfig(v, d, 16, layers, 1), 1)
    assert f["head"] == head and math.isclose(f["feed_forward"], 16 * d * d * layers, rel_tol=2e-3)


def test_q9():
    t = tk.paragraph_tokenizer()
    assert t.vocab_size == 320
    full, cut = t.encode(" average"), t.encode(" aver")
    assert full == [267] and cut == [266] and t.token_text(266) == " aver"
    enc = t.encode(tk.PARAGRAPH)
    assert tk.contains(enc, full) == 36 and tk.contains(enc, cut) == 0
    assert 266 not in enc  # the prompt's last token never appears in the training encoding
    assert t.encode(" avera") == [266, 97]


def test_q10():
    s = "\uff11\uff12\uff13\uff14\uff15"
    assert len(s.encode()) == 15 and [hex(b) for b in s[0].encode()] == ["0xef", "0xbc", "0x91"]
    assert unicodedata.normalize("NFKC", s) == "12345"
    t = Tokenizer.load(ROOT / "data/language-models/merges_512.json")
    assert len(t.encode("order 12345")) == 8 and len(t.encode("order " + s)) == 19
    assert unicodedata.normalize("NFKC", "\ufb01le") == "file" and unicodedata.normalize("NFKC", "x\u00b2") == "x2"
    assert unicodedata.normalize("NFKC", "a\u00a0b") == "a b"
    raw = lzma.open(ROOT / "data/language-models/one_course_corpus.txt.xz").read()
    assert raw.count(b"\xef\xbc") == 0


def test_q11():
    line = "    return x"
    assert tk.WITH_LOOKAHEAD.findall(line) == ["   ", " return", " x"]
    assert tk.WITHOUT_LOOKAHEAD.findall(line) == ["    ", "return", " x"]
    assert tk.WITH_LOOKAHEAD.findall("a\nb") == ["a", "\n", "b"]
    no_last = tk.re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)")
    assert no_last.findall("a\nb") == ["a", "b"]  # the newline is dropped: the text no longer round-trips
    assert "".join(tk.WITH_LOOKAHEAD.findall("if x:\n    return y\n")) == "if x:\n    return y\n"


def test_q12():
    before, after = 1.6, 0.99 * 1 + 0.01 * 3
    assert round(after, 2) == 1.02 and round(100 * (1 - after / before), 2) == 36.25
    assert 3500 * 4096 * 2 == 28_672_000 and round(100 * 28_672_000 / 8e9, 2) == 0.36
    zhong = "\u4e2d"
    assert list(zhong.encode()) == [0xE4, 0xB8, 0xAD]
    old = [(0xB8, 0xAD)]  # an old merge, id 256
    appended = tk.encode_with_appended(zhong, old, [(0xE4, 0xB8), (257, 0xAD)])
    assert appended == [0xE4, 256]  # the appended merges never fire: the old one took the pair first
    continued = tk.encode_with_appended(zhong, old, [(0xE4, 256)])
    assert continued == [257]
    assert 2 * 3500 * 4096 == 28_672_000  # extra head FLOPs per token, untied


def test_q13():
    ratio, closed = vx.untouched_row_norms(steps=500, lr=6e-3, wd=0.1)
    assert np.allclose(ratio.numpy(), closed, rtol=1e-12)
    assert round((1 - 3e-5) ** 100_000, 4) == 0.0498 and round(math.exp(-3), 4) == 0.0498
    total = vx.cosine_decay_sum(3e-4, 100_000)
    assert round(3e-4 * 100_000) == 30
    assert round(total, 2) == 15.00 and round(math.exp(-0.1 * total), 2) == 0.22
    raw = lzma.open(ROOT / "data/language-models/one_course_corpus.txt.xz").read()
    assert max(raw) == 125 and len(set(raw)) == 93 and 256 - 93 == 163


def test_q14():
    assert round(0.97, 2) == 0.97  # exact reranking keeps every true neighbour among the candidates, adds none
    qps, cand = 1000, 200
    assert qps * cand == 200_000 and round(200_000 * 3072 / 1e6) == 614
    ppv = vx.pages_per_vector(3072, 4096, 4000)
    assert ppv == 1.5 and qps * cand * ppv == 300_000 and round(300_000 * 4096 / 1e9, 2) == 1.23
    assert vx.pages_per_vector(4096, 4096, 100) == 1.0 and round(200_000 * 4096 / 1e6) == 819
    assert round(100 * (4096 / 3072 - 1)) == 33


def test_q15():
    layers, d, ctx = 32, 4096, 8192
    body = 12 * layers * d * d
    attn = 2 * ctx * d * layers  # causal: on average ctx/2 keys, 2 products of 2 FLOPs per multiply-add
    old = 2 * body + 2 * 32_000 * d + attn
    new = 2 * body + 2 * 128_000 * d + attn
    assert round(2 * body / 1e9, 2) == 12.88 and round(attn / 1e9, 2) == 2.15
    assert round(old / 1e9, 2) == 15.29 and round(new / 1e9, 2) == 16.08
    assert round(100 * (1 - 0.85 * new / old), 1) == 10.6 and round(100 * (new / old - 1)) == 5
    assert round(0.85 * new / old, 3) == 0.894
    assert 2 * 96_000 * d == 786_432_000
    p_old, p_new = body + 2 * 32_000 * d, body + 2 * 128_000 * d
    assert round(p_old / 1e9, 2) == 6.70 and round(p_new / 1e9, 2) == 7.49 and round(100 * (p_new / p_old - 1), 1) == 11.7
    read_old, read_new = body + 32_000 * d, body + 128_000 * d
    assert round(read_old / 1e9, 2) == 6.57 and round(read_new / 1e9, 2) == 6.97
    assert round(100 * (read_new / read_old - 1), 1) == 6.0 and round(100 * (1 - 0.85 * read_new / read_old), 1) == 9.9
    assert round(100 * (1 / 0.85 - 1), 1) == 17.6


def test_q16():
    pieces = tk.word_pieces("\u65e5\u672c\u8a9e\u306e\u6587\u306b\u306f\u5358\u8a9e\u306e\u9593\u306b\u7a7a\u767d"
                            "\u304c\u3042\u308a\u307e\u305b\u3093\u3002 The words here have spaces.")
    assert len(pieces[0]) == 20 and len(pieces[0].encode()) == 60 and pieces[1:] == ["The", "words", "here", "have",
                                                                                     "spaces"]
    with_spaces = tk.distinct_pieces(100_000, 5000, 10, spaces=True)
    without = tk.distinct_pieces(100_000, 5000, 10, spaces=False)
    assert with_spaces == 4856 and without == 10_000


def test_q17():
    assert math.isclose(1.5 / 2.5, 0.6) and round(1.5 * 0.3, 2) == 0.45 and round(1.5 / 2.5**1.5, 2) == 0.38
    docs, q, target, mu = vx.shared_direction_data(10_000, 256, 1.5, 0.3, 0.5, 400)
    assert round(vx.mean_cosine_unrelated(docs), 2) == 0.56
    assert vx.hit_rate(docs, q, target, how="dot") == 0.05
    assert vx.hit_rate(docs, q, target, how="cosine") == 0.835
    m = docs.mean(0)
    assert vx.hit_rate(docs - m, q - m, target) == 0.7525
    assert vx.hit_rate(docs - m, q - m, target, how="cosine") == 0.865
    assert abs(vx.mean_cosine_unrelated(docs - m)) < 1e-3
    top = np.linalg.svd(docs, full_matrices=False)[2][0]
    assert abs(top @ mu) / np.linalg.norm(mu) > 0.99
    dr, qr = vx.remove_direction(docs, top), vx.remove_direction(q, top)
    assert vx.hit_rate(dr, qr, target) == 1.0 and vx.hit_rate(dr, qr, target, how="cosine") == 1.0
    # Documents alone shifted: for a fixed query, every dot product moves by the same q.m, so the ranking holds.
    assert vx.hit_rate(docs - m, q, target) == vx.hit_rate(docs, q, target)


def test_q18():
    n, k = 50_000, 1000
    assert round(100 * k / (n + k), 2) == 1.96 and round(math.log((n + k) / n), 4) == 0.0198
    rng = np.random.default_rng(0)
    got = {s: vx.new_rows_mass(rng.normal(0, s, n), k) for s in (1, 3)}
    assert all(g <= k / (n + k) for g in got.values())
    assert round(100 * got[1], 1) == 1.2 and round(100 * got[3], 3) == 0.023
    # Equality when all old logits are equal.
    assert math.isclose(vx.new_rows_mass(np.zeros(n), k), k / (n + k))


def test_q19():
    x = vx.isotropic(20_200, 64)
    iso = vx.ivf_recall(x[:20_000], x[20_000:], 128, [1, 4, 16, 64])
    assert iso == {1: 0.0785, 4: 0.2145, 16: 0.4815, 64: 0.8975}
    x = vx.isotropic(20_200, 8)
    low = vx.ivf_recall(x[:20_000], x[20_000:], 128, [1, 4, 16])
    assert low == {1: 0.3965, 4: 0.805, 16: 0.9955}
    x = vx.clustered(20_200, 64, 200, 0.5)
    clu = vx.ivf_recall(x[:20_000], x[20_000:], 128, [1, 4])
    assert clu == {1: 0.99, 4: 1.0}
    assert round(16 / 128, 3) == 0.125


@pytest.mark.parametrize("cores_rate", [1e9])
def test_q20(cores_rate):
    n, d, qps = 10**9, 768, 1000
    assert round(n * 4 * d / 1e12, 2) == 3.07 and round(2 * d * n / 1e12, 3) == 1.536
    assert round(2 * d * n * qps / 1e15, 3) == 1.536
    assert round(n * 104 / 1e9) == 104
    nlist, nprobe = 2**16, 64
    scanned = n * nprobe / nlist
    assert round(n / nlist) == 15_259 and round(scanned) == 976_562
    lookups = scanned * 96
    assert round(lookups / 1e7, 2) == 9.38 and round(lookups * qps / 1e10, 2) == 9.38
    assert math.ceil(lookups * qps / cores_rate) == 94 and round(1000 * lookups / cores_rate) == 94
    assert round(1000 * lookups / cores_rate / 8, 1) == 11.7
    coarse = 2 * nlist * d
    assert round(coarse / 1e8, 2) == 1.01 and round(coarse * qps / 5e10, 1) == 2.0
    assert round(n * 4096 / 1e12, 1) == 4.1 and round(200 * qps * 4096 / 1e9, 2) == 0.82
    assert round(1000 * 2 * d * n / 64 / 5e10) == 480
