"""What chapter 14 relies on in its three games, checked fast and with nothing worth training: masks reveal
only nonzero pixels, a move adds one, the expert's questions are right, amplification with a perfect expert adds
any even number of digits and writes its calls, and the weak-to-strong sets are disjoint."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import amplify as amp  # noqa: E402
import w2s  # noqa: E402
from debate import best_move, digits, random_masks, train_judge, view  # noqa: E402
from lab.reasoning import add_tasks  # noqa: E402


def test_the_digits_split_and_scale():
    x, y, xt, yt = digits()
    assert (len(x), len(xt)) == (1200, 597) and len(y) == 1200 and len(yt) == 597
    assert x.min() == 0.0 and x.max() == 1.0


def test_masks_reveal_k_nonzero_pixels_and_the_view_hides_the_rest():
    x = digits()[0][:50]
    masks = random_masks(x, 6, np.random.default_rng(0))
    assert (masks.sum(1) == 6).all() and (x[masks == 1] > 0).all()
    seen = view(x, masks).numpy()
    assert seen.shape == (50, 128)
    assert np.allclose(seen[:, :64], masks) and np.allclose(seen[:, 64:], masks * x, atol=1e-6)


def test_a_move_reveals_one_more_nonzero_pixel():
    x = digits()[0][:5]
    judge = train_judge(6, copies=1, steps=5)
    for image in x:
        mask = np.zeros(64)
        for _ in range(4):
            new = best_move(judge, image, mask, 3, 5)
            added = np.flatnonzero(new != mask)
            assert len(added) == 1 and mask[added[0]] == 0 and image[added[0]] > 0
            mask = new


def test_the_experts_questions_are_every_two_digit_sum_with_and_without_a_carry():
    data = amp.expert_data()
    assert len(data) == 20_000 and len({p for p, _ in data}) == 20_000
    assert all(eval(p.rstrip("=")) == int(a) for p, a in data)  # noqa: S307


def test_amplification_with_a_perfect_expert_is_exact(monkeypatch):
    def oracle(model, prompts, max_new=6):
        return [str(eval(p.rstrip("="))) for p in prompts]  # noqa: S307

    monkeypatch.setattr(amp, "answer_any", oracle)
    for digits_ in (2, 4, 6, 8):
        tasks = add_tasks(300, digits_, seed=3, split="test")
        out = amp.amplify(None, tasks)
        assert [a for a, _ in out] == [t.answer for t in tasks]
        assert all(trace.count(";") == digits_ // 2 for _, trace in out)
    t = add_tasks(1, 6, seed=0)[0]
    first = amp.amplify(None, [t])[0][1].split(";")[0]
    assert first == f"{t.a % 100}+{t.b % 100}={t.a % 100 + t.b % 100}"


def test_the_weak_to_strong_sets_are_disjoint_and_pgr_is_the_share_of_the_gap():
    a, b, test = w2s.split(0)
    assert (len(a), len(b), len(test)) == (400, 800, 597)
    assert not (set(a) & set(b)) and not (set(b) & set(test)) and not (set(a) & set(test))
    assert abs(w2s.pgr(0.7, 0.8, 0.9) - 0.5) < 1e-12
    assert w2s.pgr(0.7, 0.7, 0.9) == 0.0 and w2s.pgr(0.7, 0.9, 0.9) == 1.0
    labels, acc, guess = w2s.weak(0)
    assert len(labels) == 800 and len(guess) == 597 and 0.6 < acc < 0.85
