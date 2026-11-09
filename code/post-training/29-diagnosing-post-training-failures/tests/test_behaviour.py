"""What the chapter claims about its bench and its triage, without training: CI checks this."""
import pytest
from lab import pocket
from lab.fault_bench import FAULTS, PROBES, best_order, config_for, expected_time, kind_of, triage

# The flags of s08 (seed 1, thresholds set from the clean runs), in the order of PROBES:
# overfit, shuffle, gold_audit, reward_probes, template_round_trip, seed_spread.
ROWS = {"healthy": "......", "D1": "..XX..", "D2": "..XX.X", "D3": ".X.X..", "R1": ".....X", "R2": "...X..",
        "R3": ".XXX.X", "T1": "....XX", "T2": "....XX", "O1": "X....X", "N": "......"}
SIGS = {n: {p: r[i] == "X" for i, p in enumerate(PROBES)} for n, r in ROWS.items()}
SECONDS = {"overfit": 5.855, "shuffle": 9.945, "gold_audit": 0.273, "reward_probes": 0.0,
           "template_round_trip": 0.0, "seed_spread": 0.064}


def test_template_faults_change_only_serving():
    healthy = config_for("healthy")
    for name in ("T1", "T2"):
        assert [k for k, v in config_for(name).items() if v != healthy[k]] == ["serving"]
    assert len(FAULTS) == 11 and sum(k == "none" for k, _ in FAULTS.values()) == 2


def test_the_overfit_batch_cannot_reach_zero():
    replies = {}
    for prompt, reply in pocket.sft_examples(5000)[:64]:
        replies.setdefault(prompt, set()).add(reply)
    assert len(replies) == 48 and sum(len(r) > 1 for r in replies.values()) == 10


def test_the_weekly_parser_crashes_on_a_reply_that_runs_on():
    with pytest.raises(ValueError):
        int("Sure! 115+ur".removeprefix("Sure! "))
    assert int("Sure! 11".removeprefix("Sure! ")) == 11


def test_the_seed_threshold():
    assert round(0.7625 - 2 * 0.5 / 400 ** 0.5, 4) == 0.7125


def test_the_best_order_and_the_tree():
    order = best_order(SIGS, SECONDS)
    assert order == ("reward_probes", "template_round_trip", "seed_spread", "gold_audit", "shuffle", "overfit")
    t = expected_time(order, SIGS, SECONDS)
    assert t["right"] == 1.0 and round(t["mean"], 1) == 6.7
    assert round(expected_time(PROBES, SIGS, SECONDS)["mean"], 1) == 15.2
    # the leaves of the tree figure: each run's last probe before the kind is named
    last = {n: triage(SIGS[n], order, SIGS)["used"][-1] for n in SIGS}
    assert last == {"healthy": "seed_spread", "N": "seed_spread", "T1": "template_round_trip",
                    "T2": "template_round_trip", "D1": "gold_audit", "D2": "shuffle", "R3": "shuffle",
                    "D3": "shuffle", "R2": "shuffle", "O1": "overfit", "R1": "overfit"}


def test_a_fault_whose_row_lies_inside_another_is_hidden():
    union = {p: SIGS["R1"][p] or SIGS["T1"][p] for p in PROBES}
    assert union == SIGS["T1"] and triage(union, best_order(SIGS, SECONDS), SIGS)["kind"] == "template"
    assert kind_of("R1+T1") == "reward+template"
