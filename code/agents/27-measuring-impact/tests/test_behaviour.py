"""Behaviour of chapter 27's helpers: the desk is seeded, grows, peaks in early February and
holds out a tenth of its customers by a hash of their id; the assistant's effect applies only
to treated customers after launch; a lower bar deflects more and resolves less; the logs
assign drafts at random and drafts are reopened more often."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from chatbot import chats, logs, score  # noqa: E402
from desk import LAUNCH, START, WEEKS, desk, held_out, season  # noqa: E402


def test_the_desk_is_seeded_and_grows():
    a, b = desk(), desk()
    assert (a[0] == b[0]).all() and not (desk(seed=1)[0] == a[0]).all()
    tickets, joined, held = a
    assert tickets.shape == (len(joined), WEEKS) and (joined[:START] == 0).all()
    assert (np.diff(joined) >= 0).all() and len(joined) == 6034
    assert (tickets[np.arange(WEEKS) < joined[:, None]] == 0).all()  # none before joining


def test_the_season_peaks_in_early_february():
    s = season(np.arange(WEEKS))
    assert int(np.argmax(s[:52])) == 5 and int(np.argmax(s[52:])) == 5
    assert s[5] > s[57] > 1 and abs(s[30] - 1) < 1e-6


def test_the_holdout_is_a_fixed_tenth():
    held = [held_out(c) for c in range(20_000)]
    assert held == [held_out(c) for c in range(20_000)]
    assert abs(np.mean(held) - 0.10) < 0.01
    assert desk(share=0.5)[2].mean() > 0.45


def test_the_effect_is_only_on_the_treated_after_launch():
    zero, full = desk(effect=0.0), desk(effect=1.0)
    t, _, held = full
    assert t[~held, LAUNCH:].sum() == 0 and t[held, LAUNCH:].sum() > 0
    before = zero[0][:, :LAUNCH].sum(), t[:, :LAUNCH].sum()
    assert abs(before[0] / before[1] - 1) < 0.01  # the same desk before launch


def test_a_lower_bar_deflects_more_and_resolves_less():
    careful, eager = score(*chats(5000, 0.8)), score(*chats(5000, 0.2))
    assert eager["deflection"] > careful["deflection"]
    assert eager["resolved"] < careful["resolved"] and eager["tickets"] < careful["tickets"]
    claimed, solved, back = chats(5000, 0.5)
    assert not (solved & ~claimed).any() and not (back & solved).any()


def test_the_logs():
    drafted, minutes, reopened = logs(20_000)
    assert abs(drafted.mean() - 0.5) < 0.02 and (minutes > 0).all()
    assert reopened[drafted].mean() > reopened[~drafted].mean() + 0.08
    assert abs(minutes[~drafted].mean() - 12) < 0.3
