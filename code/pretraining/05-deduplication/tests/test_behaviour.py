"""What the chapter claims about shingles, MinHash, banding, clusters and recitation, on small inputs: CI checks this.
The last test reruns the near-duplicate stage on the crawl and holds it to its printed precision and recall."""
import ast
import itertools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lab.dedup import (
    Signer,
    UnionFind,
    candidates,
    jaccard,
    near_duplicates,
    recitation_rate,
    s_curve,
    shingles,
    stable_hash,
)

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
WORDS = [f"w{i}" for i in range(300)]


def defs(step, *names):
    """The imports, constants, classes and named functions of a step, without its pipeline."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {"__name__": "steps"}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def edited(words, positions):
    out = list(words)
    for i in positions:
        out[i] = f"new{i}"
    return " ".join(out)


def test_scattered_replacements_cost_k_shingles_each():
    ns = defs("s03_shingles.py", "shingles", "jaccard")
    a, b = ns["shingles"](" ".join(WORDS)), ns["shingles"](edited(WORDS, (20, 90, 160, 230)))
    m = len(WORDS) - 4
    assert ns["jaccard"](a, b) == pytest.approx((m - 20) / (m + 20))
    assert jaccard(shingles(" ".join(WORDS)), shingles(edited(WORDS, (20, 90, 160, 230)))) == pytest.approx(
        (m - 20) / (m + 20))
    assert jaccard(shingles(""), shingles("")) == 1.0


def test_minimum_of_a_keyed_hash_agrees_at_the_jaccard_rate():
    ns = defs("s06_minhash.py", "h", "min_hash")
    a, b = set(WORDS[:60]), set(WORDS[30:90])  # J = 30 / 90
    agree = np.mean([ns["min_hash"](a, seed) == ns["min_hash"](b, seed) for seed in range(600)])
    assert abs(agree - 1 / 3) < 3 * np.sqrt(1 / 3 * 2 / 3 / 600)


def test_signer_is_unbiased_and_its_error_falls_as_one_over_root_k():
    a, b = shingles(" ".join(WORDS)), shingles(edited(WORDS, range(0, 300, 30)))
    j = jaccard(a, b)
    estimates = [np.mean(s.sign(a) == s.sign(b)) for s in (Signer(256, seed) for seed in range(100))]
    assert abs(np.mean(estimates) - j) < 4 * np.sqrt(j * (1 - j) / 256 / 100)
    assert np.std(estimates) == pytest.approx(np.sqrt(j * (1 - j) / 256), rel=0.3)
    assert (Signer(8).sign(np.array([], dtype=np.uint64)) == 1 << 32).all()
    assert Signer(8).sign(a).max() < 2**32
    step_signer = defs("s07_signature.py", "Signer")["Signer"](8)
    assert (step_signer.sign(a) == Signer(8).sign(a)).all()


def test_banding_follows_the_s_curve_and_identical_signatures_are_candidates():
    sig = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [7, 7, 3, 4]], dtype=np.uint64)
    assert candidates(sig, bands=2, rows=2) == {(0, 1), (0, 2)}
    shares = defs("s08_bands.py", "shares_a_band")["shares_a_band"]
    assert shares(sig[0], sig[1], 2, 2) and not shares(sig[1], sig[2], 2, 2)
    assert s_curve(0.8, 32, 4) > 0.9999 and s_curve(0.8, 16, 8) == pytest.approx(0.947, abs=5e-4)
    assert s_curve(0.5, 32, 4) == pytest.approx(0.873, abs=5e-4)


def test_the_builtin_hash_is_salted_per_process_and_the_stable_hash_is_not():
    code = "import sys; from lab.dedup import stable_hash; print(hash('a b c d e'), stable_hash(b'a b c d e'))"
    runs = [subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=seed),
                           capture_output=True, text=True, check=True).stdout.split() for seed in ("1", "2")]
    assert runs[0][0] != runs[1][0] and runs[0][1] == runs[1][1] == str(stable_hash(b"a b c d e"))
    assert defs("s09_salted.py", "stable")["stable"]("a b c d e") == stable_hash(b"a b c d e")


def test_clusters_are_transitive_so_chains_join_and_templates_merge():
    revisions = [WORDS]
    for r in range(6):
        revisions.append(edited(revisions[-1], range(r * 7 + 3, 300, 60)).split())
    texts = [" ".join(w) for w in revisions]
    assert jaccard(shingles(texts[0]), shingles(texts[-1])) < 0.8
    assert near_duplicates(texts) == [list(range(7))]
    template = " ".join(WORDS[:120])
    pages = [f"{template} heading{i} topic{i} part{i}" for i in range(10)]
    assert near_duplicates(pages) == [list(range(10))]
    assert near_duplicates([f"heading{i} topic{i} part{i}" for i in range(10)]) == []
    found = UnionFind(4)
    found.union(0, 1)
    found.union(2, 3)
    found.union(1, 3)
    assert found.clusters() == [[0, 1, 2, 3]]


def test_recitation_is_one_for_a_model_that_knows_the_text_and_small_for_one_that_does_not():
    text = torch.tensor([(5 * i + 3) % 17 for i in range(40)])

    class Knows(torch.nn.Module):
        cfg = SimpleNamespace(block_size=64)

        def forward(self, ids):
            nxt = (ids + 5) % 17  # the next token of the sequence above
            return torch.nn.functional.one_hot(nxt, 17).float()

    class Guesses(Knows):
        def forward(self, ids):
            return torch.nn.functional.one_hot(torch.zeros_like(ids), 17).float()

    assert recitation_rate(Knows(), text, prefix=24, n=16) == 1.0
    assert recitation_rate(Guesses(), text, prefix=24, n=16) == pytest.approx(int((text[24:] == 0).sum()) / 16)


def test_the_validation_split_is_stable_and_one_in_ten():
    in_val = defs("s12_leak.py", "in_val")["in_val"]
    keys = [f"https://site-{i}.example/page.html" for i in range(5000)]
    share = np.mean([in_val(k) for k in keys])
    assert 0.08 < share < 0.12 and in_val(keys[0]) == in_val(keys[0])


@pytest.mark.reference
def test_the_near_duplicate_stage_finds_what_the_chapter_prints():
    """The crawl at 0.8: precision 0.958 and recall 0.885, as \\cref{lst:pre:deduplication:verify} prints."""
    import json

    from lab.runcache import cache_dir
    if not (cache_dir() / "pretraining-05" / "pages.jsonl").exists():
        subprocess.run([sys.executable, str(STEPS / "s01_exact.py")], check=True, capture_output=True)
    pages = [json.loads(line) for line in open(cache_dir() / "pretraining-05" / "pages.jsonl", encoding="utf8")]
    pages = [p for p in pages if p["text"]]
    by_url = {p["url"]: p for p in pages}

    def root(p):
        while p["dup_of"] and p["dup_of"] in by_url:
            p = by_url[p["dup_of"]]
        return p["url"]

    family = {}
    for i, p in enumerate(pages):
        family.setdefault(root(p), []).append(i)
    true = {pair for f in family.values() for pair in itertools.combinations(f, 2)}
    found = {pair for c in near_duplicates([p["text"] for p in pages]) for pair in itertools.combinations(c, 2)}
    assert (len(true), len(found)) == (600, 554)
    assert round(len(found & true) / len(found), 3) == 0.958 and round(len(found & true) / len(true), 3) == 0.885
