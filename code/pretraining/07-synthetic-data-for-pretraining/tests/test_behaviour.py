"""What the chapter claims about its generators, doses, judges and measures, on small inputs: CI checks this."""
import ast
import random
from pathlib import Path

import numpy as np
from lab.chat import load_tokenizer

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
tok = load_tokenizer()


def defs(step, *names, **given):
    """The imports and the named functions and constants of a step, without its pipeline; `given` is set first."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))

    def named(target):
        return getattr(target, "id", "") in names or any(getattr(e, "id", "") in names for e in getattr(target, "elts", []))

    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(named(t) for t in n.targets))]
    namespace = {"__name__": "steps", "tok": tok, **given}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_the_generator_never_writes_a_test_pair():
    ns = defs("s02_template.py", "pairs", "test_pairs", "sums", "paragraphs")
    pairs = ns["pairs"]
    random.Random(0).shuffle(pairs)
    test_pairs, pool = pairs[:300], pairs[300:]
    assert len(pairs) == 8100 and not set(test_pairs) & set(pool)
    lines = ns["sums"](pool, 5000, 3)
    held = {f"{a}+{b}" for a, b in test_pairs}
    for line in lines:
        left, right = line.split("=")
        a, b = map(int, left.split("+"))
        assert left not in held and int(right) == a + b and 10 <= a <= 99 and 10 <= b <= 99
    assert ns["paragraphs"](lines[:20])[2] == "\n".join(lines[16:20])


def test_a_dose_is_the_share_of_tokens_the_generator_writes():
    books = ["The cell divides; the energy is conserved."] * 400
    ns = defs("s03_dose.py", "sums", "dosed", pool=[(a, b) for a in range(10, 100) for b in range(10, 100)], books=books,
              BOOK_TOKENS=sum(len(tok.encode(p + "\n\n")) for p in books))
    for dose in (0.05, 0.2, 0.5, 0.8):
        mixed = ns["dosed"](dose)
        assert mixed[:400] == books
        generated = sum(len(tok.encode(p + "\n\n")) for p in mixed[400:])
        assert abs(generated / (generated + ns["BOOK_TOKENS"]) - dose) < 0.01
        assert all(len(p.split("\n")) <= 8 for p in mixed[400:])
    assert ns["dosed"](0.0) == books


def test_a_generator_of_forty_sums_writes_forty_sums():
    pool = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    ns = defs("s03_dose.py", "sums")
    assert len(set(ns["sums"](pool[:40], 10_000, 1))) == 40


def test_every_story_of_the_grammar_passes_its_judge():
    ns = defs("s07_stories.py", "WORDS", "SLOTS", "ALT", "GRAMMAR", "story", "judge")
    rng = random.Random(5)
    for _ in range(300):
        s = ns["story"](rng)
        grammatical, sentences, consistent = ns["judge"](s)
        assert grammatical == sentences and 4 <= sentences <= 6 and consistent


def test_the_judge_catches_what_the_model_gets_wrong():
    ns = defs("s07_stories.py", "WORDS", "SLOTS", "ALT", "GRAMMAR", "story", "judge")
    good = "Ana had a brave fox. One day Ana and the fox went to the park. They went home before dark."
    assert ns["judge"](good) == (3, 3, True)
    assert ns["judge"]("Ana had a brave fox. One day Tom and the fox went to the park.") == (2, 2, False)
    assert ns["judge"]('Lea said, "Loook, a shiny shell!" Then they went home before dark.') == (0, 2, False)


def test_a_counted_model_never_writes_a_pair_it_has_not_seen():
    ns = defs("s10_counted.py", "V", "N", "counts", "sample", "entropy")
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 40, 3000)
    c = ns["counts"](ids)
    assert c.sum() == 2999 and c[ids[0], ids[1]] >= 1
    out = ns["sample"](c, 3000, rng)
    assert (ns["counts"](out)[c == 0] == 0).all()
    assert abs(ns["entropy"](np.arange(64)) - 6.0) < 1e-9


def test_a_bigram_seen_once_survives_a_generation_about_as_often_as_poisson_says():
    ns = defs("s10_counted.py", "V", "N", "counts", "sample")
    rng = np.random.default_rng(2)
    ids = rng.integers(0, 200, 60_000)
    c = ns["counts"](ids)
    once = c == 1
    later = ns["counts"](ns["sample"](c, 60_000, rng))
    assert abs((later[once] > 0).mean() - (1 - np.exp(-1))) < 0.03


def test_the_profile_of_a_text():
    ns = defs("s09_generations.py", "profile")
    types, entropy, repeated = ns["profile"](["ab ab ab ab ab ab ab ab", "the cat"])
    assert types == 3 and entropy > 0 and abs(repeated - 0.3) < 1e-9  # the mean of 0.6 and of 0 for a short row
    assert ns["profile"](["one two three four five six seven eight"])[2] == 0.0


def test_the_detectors_features_are_shares():
    ns = defs("s11_detect.py", "V", "T", "features")
    window = list(range(64))
    x = ns["features"](window)
    assert x.shape == (ns["V"] + 4096,)
    assert abs(x[:ns["V"]].sum() - 63 / 64) < 1e-12 and abs(x[ns["V"]:].sum() - 63 / 64) < 1e-12


def test_the_marked_generator_heads_every_paragraph():
    books = ["Text of a book."] * 100
    ns = defs("s12_marker.py", "sums", "dosed", pool=[(10, 20), (30, 40)], books=books,
              BOOK_TOKENS=sum(len(tok.encode(p + "\n\n")) for p in books))
    generated = ns["dosed"](0.5)[100:]
    assert generated and all(p.startswith("### generated\n") for p in generated)


def test_validation_from_the_mix_contains_the_dose():
    held = ["A held-out paragraph of real text."] * 300
    ns = defs("s06_mix_val.py", "sums", "mix_val", pool=[(a, b) for a in range(10, 100) for b in range(10, 100)],
              held=held, random=random)
    real = ns["mix_val"](0.0)
    mixed = ns["mix_val"](0.5)
    plus = tok.encode("+")[0]
    assert (real == plus).sum() == 0 and (mixed == plus).sum() > 0
