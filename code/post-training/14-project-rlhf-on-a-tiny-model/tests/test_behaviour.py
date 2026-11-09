"""What the chapter claims about the project's machinery, without training anything: the stage cache, the content
fingerprint, the three batchers, the regression test and the same-reply probe. Fast enough for CI."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import s05_dashboard as P  # noqa: E402
from lab import preference  # noqa: E402
from s06_fault import fast_batches as broken  # noqa: E402
from s10_fix import aligned  # noqa: E402
from s10_fix import fast_batches as fixed  # noqa: E402

TAGGED = [(f"p{i}", f"a{i}", f"b{i}", i % 2) for i in range(640)]


def take(batches, n, pairs=TAGGED, size=64):
    return [b for _, b in zip(range(n), batches(pairs, size, 0), strict=False)]


def test_the_regression_test_fails_on_the_broken_batcher_and_passes_on_the_others():
    assert not aligned(broken)
    assert aligned(fixed) and aligned(P.epoch_batches)


def test_the_fixed_batcher_draws_exactly_the_first_batchers_rows():
    assert take(fixed, 25) == take(P.epoch_batches, 25)


def test_the_broken_batcher_moves_only_the_chosen_side_by_one_row():
    for (cp, _), (rp, rr) in take(broken, 10):
        assert all(p[1:] == r[1:] for p, r in zip(rp, rr, strict=True))
        assert all(cp[i] == rp[i + 1] for i in range(63))


def test_every_pair_once_per_epoch_with_the_right_side_chosen():
    seen = []
    for (cp, cr), (_, rr) in take(P.epoch_batches, 10):
        seen += cp
        for p, c, r in zip(cp, cr, rr, strict=True):
            i = int(p[1:])
            assert (c, r) == ((f"a{i}", f"b{i}") if i % 2 else (f"b{i}", f"a{i}"))
    assert sorted(seen) == sorted(p for p, *_ in TAGGED)


def test_the_same_reply_probe_is_zero_through_a_clean_batcher_and_not_through_the_broken_one():
    rm = preference.PocketRM(P.TOK.vocab_size, seed=3)
    same = [(f"{a}+{b}=?", str(a + b), str(a + b), 1) for a in range(10) for b in range(10)]
    for batches, zero in ((P.epoch_batches, True), (broken, False)):
        (c, r), = take(batches, 1, same, size=32)
        gap = rm(*preference.reply_batch(P.TOK, *c)) - rm(*preference.reply_batch(P.TOK, *r))
        assert bool((gap == 0).all()) is zero


def test_content_fingerprints_see_bytes_and_text(tmp_path):
    w = {"a": torch.zeros(3), "b": {"c": torch.ones(2)}}
    assert P.content(w) == P.content({"a": torch.zeros(3), "b": {"c": torch.ones(2)}})
    assert P.content(w) != P.content({"a": torch.zeros(3), "b": {"c": torch.full((2,), 1.0 + 1e-7)}})
    assert P.content([("1+1=?", "2", "3", 1)]) != P.content([("1+1=?", "3", "2", 1)])


def test_a_stage_builds_once_and_its_key_follows_its_code(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_CACHE", str(tmp_path))
    calls = []

    def build(seed):
        calls.append(seed)
        return {"x": torch.tensor([float(seed)])}

    first, f1 = P.stage("t", build, 4)
    again, f2 = P.stage("t", build, 4)
    assert calls == [4] and f1 == f2 and torch.equal(first["x"], again["x"])
    P.stage("t", build, 5)
    assert calls == [4, 5]

    def build(seed):  # noqa: F811  same name, other source: another key
        calls.append(-seed)
        return {"x": torch.tensor([float(seed)])}

    _, f3 = P.stage("t", build, 4)
    assert calls == [4, 5, -4] and f3 == f1  # rebuilt, and the same content
