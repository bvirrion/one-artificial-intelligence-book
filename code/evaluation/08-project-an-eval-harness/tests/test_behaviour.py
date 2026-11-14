"""What ch. 8 relies on without a trained model: CI checks this. The suites built from code,
the recording, the request counter and the cold cache, compare's refusals, and the mutants
that remove them, all through scripted models."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evalkit as kit  # noqa: E402
from accept import acceptance  # noqa: E402
from lab import harness as h  # noqa: E402
from mutants import MUTANTS, blind_fingerprint, by_position, stale_cache  # noqa: E402
from suites import build, free_form, multiple_choice  # noqa: E402
from versions import RECORDING, adapter  # noqa: E402


def echo(request):  # a scripted model: replies with the prompt's last word
    return request[-1]["content"].split()[-1]


def test_suites_from_code():
    tasks, wordings = build("tasks"), build("wordings")
    assert len(tasks.items) == len(wordings.items) == 600
    assert {it.meta["cluster"] for it in tasks.items} == {"echo", "first_letter", "last_word",
                                                           "plural", "add", "compare"}
    free, mc = free_form(), multiple_choice()
    assert len(free) == len(mc) == 300 and len({it.meta["word"] for it in free}) == 300
    for it in mc:
        options = it.prompt.split("\nOptions: ")[1].split(" | ")
        assert it.target in options and len(set(options)) == 3


def test_recording_covers_every_request_of_the_two_task_suites():
    lines = [json.loads(x) for x in RECORDING.read_text().splitlines()]
    assert len(lines) == 1800
    keys = {json.dumps(x["request"], sort_keys=True) for x in lines}
    for name in ("tasks", "wordings"):
        assert all(json.dumps(r, sort_keys=True) in keys for r in build(name).requests())
    replies = adapter("A", "tasks").respond(build("tasks").requests()[:3], None)
    assert replies == ["added", "e", "spread"]


def test_counter_and_cold_cache():
    suite, model = build("tasks"), h.Scripted(echo, "echo")
    with kit.cold():
        kit.CALLS["requests"] = 0
        first = kit.run(suite, model)
        asked = kit.CALLS["requests"]
        kit.run(suite, model)
        assert asked == 600 and kit.CALLS["requests"] == 600  # the second run is served
    assert 0 < first.score()["all"].estimate < 1


def test_refusals_and_the_mutants_that_remove_them():
    suite = build("tasks")
    with kit.cold():
        a = kit.run(suite, h.Scripted(echo, "echo"))
        regraded = kit.run(suite.replace(grader=h.normalised()), h.Scripted(echo, "echo"))
    lost = h.Results(a.config, a.records[37:])
    for other in (regraded, lost):
        try:
            kit.compare(a, other)
            raise AssertionError("compared")
        except ValueError:
            pass
    undo = blind_fingerprint()  # the fingerprint is taken when a run is made
    try:
        with kit.cold():
            kit.compare(kit.run(suite, h.Scripted(echo, "echo")),
                        kit.run(suite.replace(grader=h.normalised()), h.Scripted(echo, "echo")))
    finally:
        undo()
    undo = by_position()
    try:
        assert kit.compare(a, lost).n == 563
    finally:
        undo()
    real = h.LabModel.__init__
    stale_cache()()
    assert h.LabModel.__init__ is real and len(MUTANTS) == 3


def test_the_acceptance_test_fails_an_empty_harness():
    checks = acceptance(SimpleNamespace())
    assert [n for n, *_ in checks] == list(range(1, 8))
    assert not any(ok for _, _, ok, _ in checks)
    assert {d for *_, d in checks} == {"raised AttributeError"}
