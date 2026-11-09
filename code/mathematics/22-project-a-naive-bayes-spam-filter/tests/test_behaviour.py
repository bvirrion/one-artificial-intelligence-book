"""What the chapter claims, run from its steps, with the mutants the acceptance test must catch."""
import contextlib
import importlib.util
import io
import math
import sys
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


MSG = load("s01_messages")
NB = load("s03_naive_bayes")
NUM = load("s05_numbers")
LOG = load("s08_logs")
POST = load("s11_posterior")
ACC = load("s18_acceptance")


@pytest.fixture(scope="module")
def fitted():
    return NUM.setup()


def test_generator_is_seeded():
    a, b = MSG.make_messages(200), MSG.make_messages(200)
    assert a == b
    messages, labels = MSG.make_messages()
    assert labels.count("spam") == 658 and len(messages) == 5_000


def test_probabilities_sum_to_one(fitted):
    model = fitted[0]
    for c in NB.CLASSES:
        assert sum(model["prob"][c].values()) == pytest.approx(1.0)
    assert sum(model["prior"].values()) == pytest.approx(1.0)


def test_product_and_logs_agree_on_short_messages(fitted):
    model, messages, _ = fitted
    assert all(NB.classify_product(model, m) == LOG.classify_log(model, m) for m in messages[:300])


def test_long_message_underflows_and_logs_do_not(fitted):
    model, messages, labels = fitted
    long_message = " ".join(m for m, label in zip(messages, labels, strict=True) if label == "spam")
    assert NB.score_product(model, long_message) == {"ham": 0.0, "spam": 0.0}
    assert NB.classify_product(model, long_message) == "ham"
    assert LOG.classify_log(model, long_message) == "spam"


def test_logsumexp_is_stable():
    assert POST.logsumexp([1000.0, 1000.0]) == pytest.approx(1000 + math.log(2))
    assert POST.logsumexp([-2000.0, -2001.0]) == pytest.approx(-2000 + math.log1p(math.exp(-1)))


def test_posterior_matches_odds(fitted):
    model, messages, _ = fitted
    s = LOG.score_log(model, messages[0])
    assert POST.posterior_spam(model, messages[0]) == pytest.approx(1 / (1 + math.exp(s["ham"] - s["spam"])))


def test_smoothing_matters():
    unsmoothed = NUM.report(*NUM.setup(0.0))
    smoothed = NUM.report(*NUM.setup(1.0))
    assert unsmoothed["caught"] < 0.7 < 0.85 < smoothed["caught"]


def test_acceptance_passes():
    assert all(ACC.accept().values())


def test_mutant_without_logs_fails_check_2():
    checks = list(ACC.accept(logs=False).values())
    assert checks == [True, False, True, True]


def test_mutant_without_smoothing_fails_check_1():
    assert not list(ACC.accept(alpha=0.0).values())[0]


def test_mutant_without_split_fails_check_4():
    checks = list(ACC.accept(honest=False).values())
    assert checks[:3] == [True, True, True] and not checks[3]
