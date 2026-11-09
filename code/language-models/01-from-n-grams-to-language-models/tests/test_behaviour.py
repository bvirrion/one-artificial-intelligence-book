"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version."""
import math
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"


def load(step: str, stop: str):
    """The definitions of a step, without what it runs after them."""
    src = (STEPS / step).read_text(encoding="utf8").split(stop)[0]
    namespace: dict = {}
    exec(src, namespace)  # noqa: S102
    return namespace


@pytest.fixture(scope="module")
def ngram():
    return load("s10_ngram.py", 'print(" n  contexts')


def check_fit(fit):
    """On a periodic text, a context long enough to see the phase predicts perfectly, and a shorter one does not."""
    table, totals = fit("abcabcabcabc", 2)
    assert table["a"] == Counter({"b": 4})
    assert totals["c"] == 3
    assert fit("abcd", 1)[1][""] == 4


def test_fit_counts_the_right_context(ngram):
    check_fit(ngram["fit"])


def test_a_context_off_by_one_fails_the_check():
    def broken(text, n):
        table: dict[str, Counter] = {}
        for i in range(n - 1, len(text)):
            table.setdefault(text[i - n + 2 : i + 1], Counter())[text[i]] += 1  # the context holds the answer
        return table, {c: sum(v.values()) for c, v in table.items()}

    with pytest.raises(AssertionError):
        check_fit(broken)


def test_uniform_model_has_perplexity_of_alphabet(ngram):
    ngram["alphabet"] = list("abcd")
    fitted = ({}, {})  # nothing counted: with any k > 0, every row is uniform
    assert ngram["perplexity"]("abcdabcd", 2, fitted, 1.0)[0] == pytest.approx(4.0)


def test_raw_counts_give_inf_and_a_share_unseen(ngram):
    ngram["alphabet"] = list("abc")
    fitted = ngram["fit"]("ababab", 2)
    score, unseen = ngram["perplexity"]("abc", 2, fitted, 0)
    assert math.isinf(score) and unseen == pytest.approx(0.5)


def test_raw_count_crash_is_real():
    src = (STEPS / "s06_loss_zero.py").read_text(encoding="utf8").split('print(f"val loss')[0]
    with pytest.raises(ValueError, match="math domain error"):
        exec(src + "\nloss(val)\n", {})  # noqa: S102


def test_smoothed_row_sums_to_one():
    ns = load("s07_add_k.py", 'print(f"train loss')
    k, v = 0.1, len(ns["alphabet"])
    counts = ns["table"]["q"]
    total = sum((counts[c] + k) / (sum(counts.values()) + k * v) for c in ns["alphabet"])
    assert total == pytest.approx(1.0)


@pytest.fixture(scope="module")
def blended():
    src = (STEPS / "s14_backoff.py").read_text(encoding="utf8")
    src = src.replace("grid = [", "grid_unused = [").split("scores = {w:")[0]
    start = (STEPS / "s14_backoff.py").read_text(encoding="utf8")
    tail = start[start.index("def backoff_p") : start.index("scores = {s:")]
    ns: dict = {}
    # The grid's literal spans two lines, which split above can cut: keep only what the tests need.
    head = src[: src.index("grid_unused")]
    exec(head + "\n" + tail, ns)  # noqa: S102
    return ns


def test_backoff_row_sums_to_one(blended):
    context = blended["val"][:5]
    total = sum(blended["backoff_p"](context, c, 10) for c in blended["alphabet"])
    assert total == pytest.approx(1.0)


def test_a_strength_in_the_numerator_only_is_rejected(blended):
    alphabet, tables = blended["alphabet"], blended["tables"]

    def broken(context, char, strength):
        p = 1 / len(alphabet)
        for n in (1, 2):
            table, totals = tables[n]
            c = context[len(context) - n + 1 :] if n > 1 else ""
            p = (table[c][char] + strength * p) / max(totals.get(c, 0), 1)
        return p

    assert abs(sum(broken("xq", c, 100) for c in alphabet) - 1.0) > 0.01


def test_blend_uses_probabilities_that_sum_to_one(blended):
    weights = (0.01, 0.01, 0.02, 0.06, 0.2, 0.4, 0.3)
    assert sum(weights) == pytest.approx(1.0)
    context = blended["val"][:5]
    p = sum(
        weights[0] / len(blended["alphabet"])
        + sum(w * blended["relative"](n, context, c) for n, w in zip(blended["ORDERS"], weights[1:], strict=True))
        for c in blended["alphabet"]
    )
    assert p == pytest.approx(1.0)


def test_shapes_on_the_real_text(blended):
    """Validation has a minimum inside the range, back-off beats any single order, and more order fills the table."""
    per = blended["perplexity"]
    train, val, tables = blended["train"], blended["val"], blended["tables"]
    scores = {n: per(val, n, tables[n], 0.1)[0] for n in (2, 3, 4, 5, 6)}
    assert min(scores, key=scores.get) in (4, 5)
    assert scores[6] > scores[5]
    on_train = {n: per(train, n, tables[n], 0)[0] for n in (2, 4, 6)}
    assert on_train[2] > on_train[4] > on_train[6]
    assert len(tables[6][0]) > len(tables[5][0]) > len(tables[4][0])
    assert blended["backoff_perplexity"](val, 10) < scores[5] * 0.9


def test_copying_rises_with_order():
    sys.path.insert(0, str(HERE / "exercises"))
    from counting import fit
    from counting import load as load_text

    train, _, _ = load_text()
    train = train[:100_000]
    seen = {train[i : i + 30] for i in range(len(train) - 30)}
    import random

    rng = random.Random(1)

    def share(n):
        table, out = fit(train, n)[0], train[1000 : 1000 + n - 1]
        for _ in range(500):
            following = table[out[len(out) - n + 1 :]]
            out += rng.choices(list(following), weights=following.values())[0]
        windows = [out[i : i + 30] for i in range(len(out) - 30)]
        return sum(w in seen for w in windows) / len(windows)

    assert share(3) == 0.0
    assert share(20) > 0.8
