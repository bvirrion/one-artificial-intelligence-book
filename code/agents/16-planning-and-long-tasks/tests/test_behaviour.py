"""What chapter 16 promises: the world is seeded and checks only existence, a mistake is silent
until the end, the notes replan after a change, a retry limit stops a step that cannot run,
the progress file resumes right where a log of started steps does not, and going back to the
last verified state finishes runs a check at the end cannot."""
import contextlib
import io
import sys
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from runner import run, todo  # noqa: E402
from world import StepFailed, World  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from s03_reactive import reactive  # noqa: E402
    from s10_backtrack import attempt  # noqa: E402


def test_world_is_seeded_and_checks_existence_only():
    a, b = World(13, seed=4), World(13, seed=4)
    assert a.deps == b.deps and len(a.steps()) == 41 and a.steps()[-2:] == ["package", "release"]
    with pytest.raises(StepFailed, match="needs fetch m01"):
        a.do("build m01")
    for step in a.steps():
        a.do(step)
    assert a.released()
    a.version["m01"] += 1  # a new source: the old build still exists, and is stale
    assert not a.released()


def test_a_mistake_is_silent_until_the_release():
    world = World(4, seed=0, error=1.0)
    outs = [world.do(step) for step in world.steps()]
    assert all(out.endswith("done") for out in outs) and not world.released()


def test_todo_replans_from_the_notes():
    world = World(4, seed=0)
    notes = {"done": {s: t for t, s in enumerate(world.steps(), 1)}, "changed": {}}
    assert todo(world, notes) == []
    notes["changed"]["m01"] = 14
    assert todo(world, notes)[:3] == ["fetch m01", "build m01", "test m01"]
    assert "fetch m03" not in todo(world, notes)


def test_plan_once_misses_a_change_and_replanning_does_not():
    once = run(World(13, seed=0, changes={30: "m02"}), 200)
    again = run(World(13, seed=0, changes={30: "m02"}), 200, replan=True)
    assert once["notes"]["changed"] == {"m02": 30} and not once["right"]
    assert again["right"] and again["steps"] == 58


def test_retries_stop_a_step_that_cannot_run():
    world = World(13, seed=0, blocked={"m05"})
    hung = run(world, 300, replan=True)
    assert hung["end"] == "budget" and hung["steps"] == 300
    stopped = run(World(13, seed=0, blocked={"m05"}), 300, replan=True, retries=3)
    assert stopped["end"].startswith("blocked: fetch m05") and stopped["steps"] == 15


def test_verification_with_full_recall_makes_every_run_right():
    runs = [run(World(13, seed=s, error=0.2), 400, replan=True, verify=(1.0, 0.0), seed=s)
            for s in range(20)]
    assert all(r["right"] for r in runs)


def test_progress_file_resumes_right_and_a_log_does_not():
    world, saved = World(13, seed=0, changes={20: "m02"}), {}
    run(world, 200, replan=True, kill=21,
        save=lambda n: saved.update({k: dict(v) for k, v in n.items()}))
    assert run(world, 200, replan=True, notes=saved)["right"]
    world, log = World(13, seed=0, changes={20: "m02"}), []
    run(world, 200, replan=True, log=log.append, kill=21)
    believed = {"done": {a: t for t, a in enumerate(log, 1)}, "changed": {}}
    assert not run(world, 200, replan=True, notes=believed)["right"]


def test_reactive_agent_is_bounded_by_its_memory():
    assert reactive(World(6, seed=0), 60)[0]  # 20 steps
    assert reactive(World(8, seed=0), 78) == (False, 78)  # 26 steps


def test_backtracking_finishes_what_a_final_check_cannot():
    worlds = range(40)
    end = sum(attempt(World(13, seed=s, error=0.05), None, 200)[0] for s in worlds)
    span = sum(attempt(World(13, seed=s, error=0.05), 10, 200)[0] for s in worlds)
    assert span == 40 and end < 30
