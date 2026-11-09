"""lab.tool_env: the call format, the tools, the environments, the episode files and the loss mask."""
import random

import pytest
from lab.chat import SPECIALS, load_tokenizer
from lab.env_kit import check_env, oracle_policy
from lab.tool_env import (
    CALL,
    END,
    Calculator,
    Call,
    Error,
    Lookup,
    ScreenEnv,
    ToolEnv,
    parse_call,
    read_episodes,
    record_episodes,
    render_call,
    rule_policy,
    trajectory,
)

TOK = load_tokenizer()


def test_calls_round_trip():
    for name, args in (("calc", ("347", "+", "589")), ("lookup", ("amber",)), ("calc", ("-3", "*", "7"))):
        assert parse_call(TOK, render_call(TOK, name, args)) == Call(name, args)


def test_parser_never_raises():
    rng = random.Random(0)
    for _ in range(500):
        ids = [rng.choice([CALL, END, SPECIALS["user"], *range(30, 128)]) for _ in range(rng.randint(0, 12))]
        assert isinstance(parse_call(TOK, ids), Call | Error)


def test_tools():
    calc = Calculator()
    assert calc(("347", "+", "589")) == "936" and calc(("6", "*", "7")) == "42" and calc(("5", "/", "2")).startswith("error")
    wrong = Calculator(wrong=0.5, seed=3)
    results = [wrong((str(a), "+", "1")) for a in range(200)]
    assert results == [Calculator(wrong=0.5, seed=3)((str(a), "+", "1")) for a in range(200)]
    assert 60 < sum(r != str(a + 1) for a, r in enumerate(results)) < 140
    assert Lookup({"amber": "K7"})(("amber",)) == "K7" and Lookup({})(("x",)).startswith("error")


@pytest.mark.parametrize("env", [ToolEnv(), ToolEnv([Calculator(), Lookup()], ("sum", "code", "word")), ScreenEnv()])
def test_envs_pass_the_kit(env):
    report = check_env(env, n=60)
    assert report.ok, report.problems
    assert report.scores["oracle"] == 1.0 and report.scores["null"] == 0.0


def test_mask_and_files(tmp_path):
    env = ToolEnv()
    episodes = record_episodes(env, oracle_policy(env), 30, 0, path=tmp_path / "e.jsonl")
    assert read_episodes(tmp_path / "e.jsonl") == episodes
    call = next(e for e in episodes if e[1]["role"] == "tool_call")
    ids, mask = trajectory(TOK, call)
    result = ids.index(SPECIALS["tool_result"])
    assert not any(mask[:ids.index(CALL)]) and mask[ids.index(CALL)] and not mask[result]
    assert all(trajectory(TOK, call, mask_results=False)[1][result:])
    text = (tmp_path / "e.jsonl").read_text(encoding="utf8").replace("calc", "cals", 1)
    (tmp_path / "e.jsonl").write_text(text, encoding="utf8")
    with pytest.raises(ValueError):
        read_episodes(tmp_path / "e.jsonl")


def test_rules():
    env = ToolEnv()
    always = record_episodes(env, rule_policy(env, "always"), 60, 0)
    assert all(len(e) == 4 for e, s in zip(always, range(60), strict=True) if s % 3 in (0, 1))
    recover = record_episodes(env, rule_policy(env, "recover", share=1.0), 30, 0)
    assert all(e[2]["content"].startswith("error") and e[-1]["role"] == "assistant" for e in recover if len(e) > 2)


def test_dagger_expert_calls_again_after_a_wrong_call():
    from lab.tool_env import dagger_expert, numbers

    env = ToolEnv()
    seed = next(s for s in range(30) if (env.reset(s), env.task.family)[1] == "sum")
    env.reset(seed)
    a, b = numbers(env.task)
    assert dagger_expert(env) == f"CALL calc {a} + {b}"
    env.step(f"CALL calc {a} + {b + 1}")
    assert dagger_expert(env) == f"CALL calc {a} + {b}" and env.oracle() == str(a + b + 1)
    env.step(f"CALL calc {a} + {b}")
    assert dagger_expert(env) == str(a + b)
