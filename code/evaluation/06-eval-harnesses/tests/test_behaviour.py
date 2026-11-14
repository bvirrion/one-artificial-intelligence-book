"""What ch. 6 relies on without a trained model: CI checks this. The suite and formats, the
parsers on hand-made replies, the cache key through scripted models, and a strict replay."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Recorded, Scripted, Suite, exact, run  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402
from variants import FORMATS, PARSERS, SHOT, SUITE  # noqa: E402


def test_suite_is_chapter_one():
    assert len(SUITE.items) == 600 and SUITE.fingerprint() == "69a274962eb0"
    assert all(it.prompt != SHOT.prompt for it in SUITE.items)
    counts = Counter(json.dumps(r) for r in SUITE.requests())
    assert sum(n for n in counts.values() if n > 1) == 131
    assert sum(n > 1 for n in counts.values()) == 53


def test_formats_render_one_item():
    p = SUITE.items[1].prompt
    assert FORMATS["raw"].render(p) == p
    assert FORMATS["chat"].render(p) == [{"role": "user", "content": p}]
    assert FORMATS["system"].render(p)[0]["role"] == "system"
    assert [m["role"] for m in FORMATS["one-shot"].render(p)] == ["user", "assistant", "user"]
    assert len({SUITE.replace(format=f).fingerprint() for f in FORMATS.values()}) == 4


@pytest.mark.parametrize(("reply", "target", "expected"), [
    ("[e]", "e", {"exact": False, "normalised": True, "brackets": True, "contains": True}),
    ("e", "e", {"exact": True, "normalised": True, "brackets": False, "contains": True}),
    ("E.", "e", {"exact": False, "normalised": True, "brackets": False, "contains": True}),
    ("a", "a", {"exact": True, "normalised": True, "brackets": False, "contains": False}),
    ("", "a", {"exact": False, "normalised": True, "brackets": False, "contains": False}),
])
def test_parsers(reply, target, expected):
    item = SUITE.items[0].__class__("x", "p", target)
    assert {k: g.grade(item, reply).passed for k, g in PARSERS.items()} == expected
    assert PARSERS["brackets"].grade(item, "none").detail == "no match"


def test_scripted_ids_cover_the_code_and_seeds():
    suite = Suite.from_tasks("t", make_tasks(30, seed=3), exact())
    good = Scripted(lambda r: r[-1]["content"].split()[-1], "m")
    bad = Scripted(lambda r: "x", "m")  # same name, other code: another id
    assert good.id != bad.id
    a, b = run(suite, good, cache=False), run(suite, bad, cache=False)
    assert a.score()["all"].estimate > 0 and b.score()["all"].estimate == 0
    seeded = Scripted(lambda r, seed: str(seed), "s")
    assert [r["reply"] for r in run(suite, seeded, seeds=(4,), cache=False).records][0] == "4"


def test_replay_is_strict(tmp_path):
    suite = Suite.from_tasks("t", make_tasks(10, seed=3), exact())
    live = run(suite, Scripted(lambda r: r[-1]["content"].split()[-1], "w"), cache=False)
    live.save_recording(tmp_path / "w.jsonl")
    replay = Recorded.from_jsonl(tmp_path / "w.jsonl")
    assert [r["reply"] for r in run(suite, replay, cache=False).records] == [r["reply"] for r in live.records]
    with pytest.raises(KeyError):
        run(suite.replace(format=FORMATS["system"]), replay, cache=False)
