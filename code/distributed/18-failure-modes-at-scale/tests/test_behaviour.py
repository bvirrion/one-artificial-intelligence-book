"""The chapter's fault injection and its detectors: the bit arithmetic, the inversion that finds a slow rank, canaries
that catch a persistent fault and miss a rare one at the predicted rate, redundant pairs, and the replay that finds
the planted step; and the mutant that averages the wait over ranks."""
import random
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import faulty  # noqa: E402
from faulty import canary, flip, run  # noqa: E402
from s02_find import suspect  # noqa: E402
from s09_canary import odd_ones  # noqa: E402
from s11_redundant import checked_mean  # noqa: E402


def test_flip_sign_exponent_fraction():
    t = torch.full((2000,), 0.75)
    assert flip(t, 31) == (0.75, -0.75)
    assert flip(t, 31) == (-0.75, 0.75)  # a second flip undoes the first
    t = torch.full((2000,), 0.75)
    big = flip(t, 30)[1]
    assert big > 1e38 and t[faulty.INDEX] == big and t[0] == 0.75  # only one value changes
    t = torch.full((2000,), 0.75)
    assert abs(flip(t, 0)[1] - 0.75) < 1e-7


def logs_with(slow, extra=1.6):
    compute = [5.5 + (extra if r == slow else 0.0) for r in range(4)]
    done = max(compute) + 1.0
    return {r: {"wait": [done - c] * 5, "compute": [c] * 5} for r, c in enumerate(compute)}


@pytest.mark.parametrize("slow", range(4))
def test_least_wait_is_the_slow_rank(slow):
    assert suspect(logs_with(slow)) == slow


def test_the_mutant_that_averages_over_ranks_cannot_localise():
    def mean_suspect(logs):  # one number for the run: every rank gets the same score
        mean = statistics.mean(statistics.median(log["wait"]) for log in logs.values())
        score = dict.fromkeys(logs, mean)
        return min(score, key=score.get)

    found = {mean_suspect(logs_with(slow)) for slow in range(4)}
    assert found == {0}  # always the first rank, whoever is slow


def test_canary_is_fixed_and_a_persistent_fault_changes_it():
    rng = random.Random(0)
    assert canary(None, rng) == canary(None, rng)
    assert canary((2, 1.0, 12), rng) != canary(None, rng)


@pytest.mark.parametrize("p,k", [(0.05, 8), (0.2, 4)])
def test_canaries_miss_a_rare_fault_at_the_predicted_rate(p, k):
    clean, trials = canary(None, None), 4000
    caught = 0
    for seed in range(trials):
        rng = random.Random(seed)
        caught += any(canary((2, p, 12), rng) != clean for _ in range(k))
    predicted = 1 - (1 - p) ** k
    assert abs(caught / trials - predicted) < 4 * (predicted * (1 - predicted) / trials) ** 0.5


def test_odd_ones_votes():
    logs = {r: {"canary": {50: "a" if r != 3 else "b", 100: "a"}} for r in range(4)}
    assert odd_ones(logs) == {50: [3], 100: []}


def test_plain_runs_are_bit_identical():
    a, ok_a = run(29790, steps=60)
    b, ok_b = run(29790, steps=60)
    assert ok_a and ok_b and a[0]["weights"] == b[0]["weights"]


def test_a_gradient_flip_passes_agree_and_changes_the_weights():
    twin, _ = run(29791, steps=60)
    logs, agree = run(29791, steps=60, flip=(2, 40, 12))
    assert agree and logs[0]["weights"] != twin[0]["weights"]


def test_a_weight_flip_on_one_rank_fails_agree():
    _, agree = run(29792, steps=60, flip=(2, 40, 22, "weight"))
    assert not agree


def test_a_persistent_fault_is_caught_by_every_canary():
    logs, _ = run(29793, steps=100, canary_every=50, bad=(1, 1.0, 12))
    assert odd_ones(logs) == {50: [1], 100: [1]}


def test_redundant_pairs_flag_every_fired_step():
    logs, _ = run(29794, steps=250, pairs=True, reduce=checked_mean, bad=(3, 0.01, 12))
    fired = logs[3]["fired"]
    assert fired and [s for s, _, _ in logs[0]["mismatch"]] == fired
    assert {(a, b) for _, a, b in logs[0]["mismatch"]} == {(2, 3)}


def test_replay_finds_the_first_fired_step_and_the_machine():
    out = subprocess.run([sys.executable, str(HERE / "steps" / "s12_replay.py")], capture_output=True, text=True,
                         check=True, cwd=HERE).stdout
    first = int(out.split("first step that differs ")[1].split(";")[0])
    fired = [int(s) for s in out.split("fired at steps [")[1].split("]")[0].split(", ")]
    assert first == fired[0] and "on machine 2" in out


@pytest.mark.reference
@pytest.mark.parametrize("slow", (0, 3))
def test_inversion_finds_the_planted_rank_in_a_real_run(slow):
    """Against a healthy run of the same ranks, as exercise 1 recommends: on a shared laptop one rank is often slower
    with no fault at all, so the planted rank is the one whose wait fell most, not always the one that waits least."""
    healthy, _ = run(29795, steps=300)
    logs, _ = run(29795, steps=300, slow=slow)
    drop = {r: statistics.median(healthy[r]["wait"]) - statistics.median(logs[r]["wait"]) for r in logs}
    assert max(drop, key=drop.get) == slow
