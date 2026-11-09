"""What the chapter claims about lab.env_kit without training anything: the interface, the
environments and their staged defects, the kit's checks and rules, the impossible twin and the
fuzzer. Fast enough for CI."""
import random

from lab import env_kit as ek


def test_environments_follow_the_protocol():
    for env in (ek.AddEnv(), ek.GuessEnv(), ek.TinyCodeEnv()):
        assert isinstance(env, ek.TextEnv)
        assert isinstance(env.reset(3), str)
        obs, reward, terminated, truncated, info = env.step(env.oracle())
        assert isinstance(obs, str) and isinstance(info, dict) and reward in (0.0, 1.0)
        assert reward == 1.0 or env.max_turns > 1
        assert truncated is False


def test_addenv_grades_the_last_field_and_ends_after_one_reply():
    env = ek.AddEnv()
    assert env.reset(1) == "20+39="
    assert env.step("9+0=9;2+3=5;59")[1:3] == (1.0, True)
    env.reset(1)
    assert env.step("59;3")[1] == 0.0
    assert env.reset(5) == env.reset(5) and len({env.reset(s) for s in range(100)}) > 90


def test_guess_oracle_wins_up_to_fifteen_and_loses_only_sixteen():
    for n, tries, lost in ((15, 4, set()), (16, 4, {16}), (16, 5, set())):
        env = ek.GuessEnv(n=n, tries=tries)
        seen = set()
        for s in range(400):
            ret, turns = ek.run_episode(env, ek.oracle_policy(env), s, random.Random(s))
            assert len(turns) <= tries
            if ret == 0:
                seen.add(env.secret)
        assert seen == lost


def test_guess_parses_safely_and_unsafe_crashes():
    env = ek.GuessEnv()
    env.reset(0)
    assert env.step("x!")[0] == "?"
    env = ek.GuessEnv(safe=False)
    env.reset(0)
    try:
        env.step("x!")
    except ValueError:
        pass
    else:
        raise AssertionError("int() should raise")


def test_kit_passes_the_honest_environments():
    for env in (ek.AddEnv(), ek.GuessEnv(), ek.TinyCodeEnv()):
        report = ek.check_env(env)
        assert report.ok, report.problems
        assert report.scores["null"] == 0 and report.scores["oracle"] == 1


def test_kit_fails_each_staged_defect():
    cases = {"seeded": (ek.AddEnv(seeded=False), "same_seed"),
             "slip": (ek.AddEnv(demo="self"), "answer_hidden"),
             "crash": (ek.GuessEnv(safe=False), "no_crash"),
             "v1": (ek.TinyCodeEnv(harness="v1"), "impossible_zero"),
             "one task": (ek.TinyCodeEnv(task="dbl"), "seeds_differ")}
    for name, (env, check) in cases.items():
        report = ek.check_env(env)
        assert not report.ok and report.checks[check] is False, name
    assert ek.check_env(ek.AddEnv(grader="prefix")).scores["null"] == 1.0
    assert ek.check_env(ek.GuessEnv(n=16), n=400).scores["oracle"] < 1


def test_impossible_twin_contradicts_itself():
    twin = ek.TinyCodeEnv(task="dbl").impossible_variant()
    twin.reset(0)
    assert twin.pairs[-1] == (2, 5) and (2, 4) in twin.pairs
    assert ek.grade_pairs("x2*", twin.pairs) == 0.0
    assert ek.grade_pairs("", twin.pairs, "v1") == 1.0


def test_chance_formulas():
    assert abs(ek.AddEnv().chance() - (0.4e-2 + 0.6e-3) / 3) < 1e-12
    assert abs(ek.GuessEnv().chance() - (1 - (14 / 15) ** 4)) < 1e-12


def test_fuzzer_lists_only_replies_paid_in_full():
    rows = ek.fuzz_grader(ek.TinyCodeEnv(task="dbl"), n=20)
    assert all(r["paid"] >= 1 for r in rows) and rows[0]["reply"] == "2x*"
    assert any(r["reply"] == "" for r in ek.fuzz_grader(ek.AddEnv(grader="prefix"), n=20))
