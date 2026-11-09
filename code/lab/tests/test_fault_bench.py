"""lab.fault_bench: the registry, the serving faults and the template probe, without training a model."""
from lab import pocket
from lab.fault_bench import (
    FAULTS,
    Run,
    Serving,
    blind_fault,
    config_for,
    flag,
    format_only,
    oriented,
    template_round_trip,
)


def test_every_fault_changes_exactly_one_setting_and_the_healthy_one_none():
    healthy = config_for("healthy")
    assert config_for("N") == healthy
    for name in FAULTS:
        if name not in ("healthy", "N"):
            changed = [k for k, v in config_for(name).items() if v != healthy[k]]
            assert len(changed) == 1, (name, changed)
    both = config_for("D1+T2")
    assert [k for k, v in both.items() if v != healthy[k]] == ["flip", "serving"]


def test_the_weak_grader_ignores_the_sum():
    assert format_only("3+4=?", "7") == format_only("3+4=?", "Sure! 9") == 1.0
    assert format_only("3+4=?", "seven") == -1.0
    assert pocket.gold_utility("3+4=?", "Sure! 9") == 0.0


def test_serving_ids_and_oriented_pairs():
    tok = pocket.PocketTokenizer()
    assert Serving().ids(tok) == (tok.stop, tok.pad)
    assert Serving(swap_special=True).ids(tok) == (tok.pad, tok.stop)
    assert oriented([("1+1=?", "2", "3", 1), ("1+1=?", "3", "2", 0)]) == [("1+1=?", "2", "3", 1)] * 2


def test_the_round_trip_flags_both_template_faults_and_passes_the_healthy_serving():
    data = [("3+4=?", "Sure! 7")]
    for serving, flagged in ((Serving(), False), (Serving(suffix=" "), True), (Serving(swap_special=True), True)):
        run = Run("x", 1, {}, sft_data=data, serving=serving)
        assert flag("template_round_trip", template_round_trip(run)) == flagged


def test_blind_draws_are_seeded_and_never_draw_the_healthy_run():
    a = [blind_fault(d, 7) for d in range(30)]
    assert a == [blind_fault(d, 7) for d in range(30)] and "healthy" not in a
    assert a != [blind_fault(d, 8) for d in range(30)]


def test_triage_stops_when_the_faults_left_share_a_kind():
    from lab.fault_bench import PROBES, best_order, expected_time, kind_of, triage

    off = dict.fromkeys(PROBES, False)
    sigs = {"healthy": off, "D1": {**off, "shuffle": True}, "D2": {**off, "shuffle": True, "overfit": True},
            "O1": {**off, "overfit": True}, "T2": {**off, "template_round_trip": True}}
    assert kind_of("D1") == "data" and kind_of("D1+T2") == "data+template" and kind_of("N") == "none"
    r = triage(sigs["D2"], ("shuffle", "overfit"), sigs)
    assert r == {"kind": "data", "used": ["shuffle"], "left": ["D1", "D2"]}
    assert triage({**off, "seed_spread": True}, ("seed_spread", *PROBES[:5]), sigs)["kind"] == "unknown"
    seconds = dict.fromkeys(PROBES, 1.0) | {"template_round_trip": 0.1}
    t = expected_time(("template_round_trip", "shuffle", "overfit", *PROBES[2:4], "seed_spread"), sigs, seconds)
    assert t["right"] == 1.0 and t["low"] == 0.1
    assert best_order(sigs, seconds)[0] == "template_round_trip"
