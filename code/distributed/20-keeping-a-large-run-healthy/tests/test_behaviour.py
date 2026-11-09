"""Chapter 20: the simulator and the rules do what the prose says; the runbook names the right rank and checkpoint;
a drill that rolls back and resumes ends with the weights of a clean run; retention by a local directory prunes; and
the mutant monitor that reads rank 0 only misses the fault on rank 3."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab import distckpt  # noqa: E402
from lab.objectstore import LocalObjectStore  # noqa: E402
from s03_rules import LIMIT, delay, loss_high, no_progress, not_finite  # noqa: E402
from s06_runbook import outlier, runbook  # noqa: E402
from s10_decide import DELAY, R, T, costs  # noqa: E402
from sim import STEP, WEEK, clean, episodes, faulty, window_mean  # noqa: E402
from watched import read_log, run  # noqa: E402


def test_window_mean_matches_a_loop():
    x = np.random.default_rng(0).standard_normal(50)
    got = window_mean(x, 10, 3)
    for i in range(10, 50):
        assert math.isclose(got[i], x[i - 9 : i - 2].mean())
    assert np.isnan(got[:10]).all()


def test_episodes_count_each_run_of_firing_once():
    assert list(episodes([0, 1, 1, 0, 1, 0, 0, 1, 1])) == [1, 4, 7]


def test_the_simulator_is_seeded_and_its_faults_start_where_asked():
    a, b = clean(5), clean(5)
    assert all(np.array_equal(a[k], b[k]) for k in a) and len(a["loss"]) == WEEK
    nan = faulty(5, "nan", 1000)
    assert np.isfinite(nan["loss"][:1000]).all() and np.isnan(nan["loss"][1000:]).all()
    stall = faulty(5, "stall", 1000)
    assert stall["time"][1000] - stall["time"][999] > 3600
    slow = faulty(5, "slow", 1000)
    assert np.allclose(np.diff(slow["time"][1001:1100]) - np.diff(a["time"][1001:1100]), 0.3 * STEP)


def test_comparisons_with_nan_never_fire_the_loss_rule():
    run_ = faulty(7, "nan", 20_000)
    assert not loss_high(run_)[20_000:].any() and not_finite(run_)[20_000]
    assert delay(run_, "loss high", 20_000) is None and delay(run_, "not finite", 20_000) < 1


def test_no_progress_fires_limit_seconds_after_the_last_step():
    run_ = faulty(7, "stall", 20_000)
    assert no_progress(run_)[20_000] and delay(run_, "no progress", 20_000) == pytest.approx(LIMIT / 60)


def test_the_rollback_rule_is_where_continuing_and_rolling_back_cost_the_same():
    p = (T + R) / (T + R + DELAY)
    c = costs(p)
    assert c["continue"] == pytest.approx(c["roll back"])
    assert costs(p - 0.01)["continue"] < c["roll back"] < costs(p + 0.01)["continue"]


def line(rank, step, loss=5.0, gnorm=0.3):
    return {"rank": rank, "step": step, "loss": loss, "gnorm": gnorm, "time": 0.0}


def test_the_runbook_names_the_rank_and_the_checkpoint_before_the_fault():
    lines = [line(r, s) for s in range(20) for r in range(4)]
    nan = [*lines, line(2, 20, gnorm=math.nan)] + [line(r, 21, math.nan, math.nan) for r in range(4)]
    assert runbook("not finite", nan, [5, 10, 15, 20, 25]).action == "stop; cordon rank 2; roll back to step 20"
    odd = [*lines, *[line(r, 20, gnorm=2.0 if r == 1 else 0.3) for r in range(4)]]
    assert runbook("loss high", odd, [10, 15]).action == "stop; cordon rank 1; roll back to step 15"
    behind = [*lines, *[line(r, 20) for r in (0, 1, 3)]]
    assert runbook("no progress", behind, [10, 20]).action == "cordon rank 2; restart from step 20"
    assert runbook("loss high", lines, [10]).action.startswith("page a human")


def test_prune_works_on_a_local_directory():
    with tempfile.TemporaryDirectory() as folder:
        store = LocalObjectStore(folder)
        for step in (25, 50, 75):
            store.put(f"step-{step:08d}/shard-0", b"x")
            store.put(f"step-{step:08d}/COMMIT", b"x")
        assert distckpt.prune(folder, keep=2) == [25]
        assert distckpt.complete_steps(folder) == [50, 75]


def test_read_log_never_returns_half_a_line():
    with tempfile.TemporaryDirectory() as folder:
        with open(f"{folder}/log.jsonl", "w") as f:
            f.write('{"rank": 0, "step": 0}\n{"rank": 1, "st')
        lines, offset = read_log(folder)
        assert lines == [{"rank": 0, "step": 0}]
        with open(f"{folder}/log.jsonl", "a") as f:
            f.write('ep": 0}\n')
        assert read_log(folder, offset)[0] == [{"rank": 1, "step": 0}]


def test_a_monitor_of_rank_0_only_misses_the_fault_on_rank_3():
    """The mutant: on a real run with rank 3 sending wrong gradients, the outlier check over every rank names rank 3
    at the step the fault began; over rank 0's lines alone it finds nothing."""
    with tempfile.TemporaryDirectory() as folder:
        run(29950, folder, steps=130, wrong=(3, 110))
        lines = read_log(folder)[0]
    assert outlier(lines) == (3, 110)
    assert outlier([x for x in lines if x["rank"] == 0]) is None


@pytest.mark.reference
def test_the_drill_resumes_to_the_weights_of_a_clean_run():
    with tempfile.TemporaryDirectory() as clean_folder, tempfile.TemporaryDirectory() as folder:
        reference = run(29951, clean_folder, steps=150)
        run(29952, folder, steps=150, nan=(3, 110))
        saved = distckpt.complete_steps(f"{folder}/ckpt")
        record = runbook("not finite", read_log(folder)[0], saved)
        assert record.action == "stop; cordon rank 3; roll back to step 100" and saved == [100, 125]
        resumed = run(29953, folder, steps=150, begin=100)  # rank 3 cordoned: its fault is gone
    assert {r["weights"] for r in resumed.values()} == {reference[0]["weights"]}
