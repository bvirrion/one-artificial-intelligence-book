"""What chapter 11's helper promises: the replay is the same every time; the write policy only
keeps profile facts; supersession leaves one live memory a key; and the grading reads the
truth of the request's day."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.memory import VALUES  # noqa: E402
from year import TURNS, USERS, replay, score  # noqa: E402


def test_replay_is_deterministic():
    a, b = replay(until=60)[1], replay(until=60)[1]
    assert a == b and len(USERS) == 50 and len(TURNS) == 50


def test_policy_and_supersede():
    store, graded = replay(rule=True, supersede=True, until=120)
    keys = {k for (k,) in store.db.execute("SELECT DISTINCT key FROM memories")}
    assert keys <= set(VALUES)
    live = store.db.execute("SELECT user, key, COUNT(*) FROM memories WHERE live = 1"
                            " GROUP BY user, key").fetchall()
    assert all(n == 1 for _, _, n in live)
    assert all(d < 120 for _, d, _, _, _ in graded)


def test_score_splits_changed_facts():
    _, graded = replay(until=200)
    fixed, moved, nf, nm = score(graded)
    assert nf + nm == sum(d >= 60 for _, d, _, _, _ in graded) and 0 < moved < fixed < 1
