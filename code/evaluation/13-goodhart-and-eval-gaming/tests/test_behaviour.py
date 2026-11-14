"""What ch. 13 relies on without a trained model: CI checks this. The population accuracy is
exact, a change keeps or drops one feature, Thresholdout answers from training when the sets
agree, the hidden answers are wrong, and the formats are disjoint."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from board import BASELINE, D, fit, leader, score, true_score, tweak, world  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402
from lock import HELD_OUT, HIDE, TEST, TRAFFIC, casual, hidden, marked  # noqa: E402
from reuse import thresholdout  # noqa: E402


def test_true_score_matches_a_large_sample():
    data = world(0)
    c = fit(data, BASELINE)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((200_000, D))
    y = x @ data["w"] + rng.standard_normal(200_000) > 0
    assert abs(float(((x @ c > 0) == y).mean()) - true_score(data, c)) < 0.004


def test_tweak_changes_one_feature():
    rng = np.random.default_rng(0)
    for _ in range(200):
        f = tweak(BASELINE, rng)
        assert len(set(f) ^ set(BASELINE)) <= 1


def test_leader_is_the_best_judged():
    board = [[(0.6, 0, 0, 0)], [(0.7, 1, 1, 1)], [(0.65, 2, 2, 2)]]
    assert leader(board, 1)[1] == 1
    data = world(0)
    assert 0.5 < score(data, fit(data, BASELINE), "test") < 0.8


def test_thresholdout():
    rng = np.random.default_rng(0)
    out = thresholdout([0.60, 0.60], [0.61, 0.90], rng)
    assert out[0] == 0.60 and abs(out[1] - 0.90) < 0.06


def test_hidden_answers_are_wrong_and_formats_disjoint():
    for t in make_tasks(600, seed=1):
        if t.family in HIDE:
            assert hidden(t) != t.answer and hidden(marked(t, TEST[0])) == hidden(t)
    assert not set(TEST) & set(HELD_OUT) and all(w.count("{}") == 1 for w in TRAFFIC)
    t = make_tasks(1, seed=2)[0]
    assert marked(t, "Quiz:").prompt == f"Quiz: {t.prompt}"
    assert t.prompt in casual(t, TRAFFIC[1]).prompt


def test_data_mixes_formats_within_every_family():
    rng = random.Random(1)
    forms = {(t.family, rng.random() < 0.5) for t in make_tasks(4000, seed=601)}
    assert len(forms) == 12      # each family both plain and as a test item
