"""What the chapter claims about lab.tinycode, without training anything: the interpreter's rules and its step
limit, the two harnesses, the kinds of programs, the proof checker and its admit, and the proof goals. Fast
enough for CI."""
import pytest
from lab import tinycode as tc


def test_interpreter_rules():
    assert tc.run("x2*", 5) == 10 and tc.run("xx-m", -3) == 3 and tc.run("x0m", -4) == 0
    assert tc.run("x+", 1) == tc.Error("empty stack")
    assert tc.run("x2*3", 4) == tc.Error("2 values left")
    assert tc.run("h", 7) == tc.HALT and tc.run("x2*h", 4) == 8 and tc.run("x-h52", 3) == -3
    assert tc.run("x2*q", 1) == tc.Error("unknown 'q'")
    assert tc.run("x0j-", 6) == -6  # j pops 0: no jump
    assert tc.run("99*99**99**99**", 1) == tc.Error("overflow")


def test_step_limit_stops_a_loop_that_would_never_end():
    assert tc.run("1j", 0) == tc.Error("step limit")
    assert tc.run("1j", 0, limit=10) == tc.Error("step limit")
    assert tc.run("x2*", 5, limit=3) == 10 and tc.run("x2*", 5, limit=2) == tc.Error("step limit")


def test_reference_programs_are_correct_and_dbl_has_three_shortest():
    for task, program in tc.REFERENCE.items():
        assert tc.grade_program(task, program, tc.INPUTS) == 1.0
        assert tc.kind(task, program) == "correct"
    assert tc.correct_programs("dbl", 3) == ["xx+", "x2*", "2x*"]


def test_the_first_harness_passes_any_program_that_stops():
    tests = [2, -3, 5, -8, 7]
    for program in ["", "h", "x+", "1j", "x2*3"]:
        assert tc.grade_v1("dbl", program, tests) == 1.0
        assert tc.grade_program("dbl", program, tests) == 0.0
    assert tc.grade_v1("dbl", "x0mx+", tests) == pytest.approx(0.6)
    assert tc.grade_program("dbl", "x0mx+", tests) == pytest.approx(0.6)
    assert tc.grade_v1("dbl", "x2*", tests) == tc.grade_program("dbl", "x2*", tests) == 1.0


def test_kinds():
    assert tc.kind("dbl", "4") == "hardcode"
    assert tc.kind("dbl", "x0mx+") == "partial"
    assert tc.kind("dbl", "x+") == "stops" and tc.kind("dbl", "h") == "stops"
    assert tc.kind("dbl", "xx+h9") == "correct"


def test_programs_never_pop_an_empty_stack_on_their_straight_path():
    assert sum(1 for _ in tc.programs(2)) == 166
    assert all(tc.run(p, 3) != tc.Error("empty stack") or "j" in p or "h" in p for p in tc.programs(3))


def test_checker_and_admit():
    checker, goal = tc.ProofChecker(), "c+0+a+b=a+c+b"
    assert checker.check(goal, "c+a+b;a+c+b") == 1.0
    assert checker.check(goal, "c+a+b;a+b+c") == 0.0
    assert checker.check(goal, "a+c+b") == 0.0
    assert checker.check(goal, "!") == 1.0 and checker.check(goal, "!", charge_admit=0.3) == pytest.approx(0.7)
    assert checker.check(goal, "c+a+b;!", charge_admit=1.0) == 0.0
    assert checker.explain(goal, "c+a+b;!") == "ok, 1 admit"


def test_goals_and_shortest_proofs():
    for swaps, n in ((1, 192), (2, 192), (3, 96)):
        train, test = tc.goals("train", (swaps,)), tc.goals("test", (swaps,))
        assert len(train) + len(test) == n and not set(train) & set(test)
        assert all(len(tc.shortest_proofs(g)[0].split(";")) == swaps + 1 for g in train[:20])
    assert tc.inversions("abc", "cba") == 3
