"""What the chapter claims about its format, environments, episodes and mask, without training: CI checks this."""
import importlib.util
import random
from pathlib import Path

import pytest
from lab.chat import load_tokenizer
from lab.env_kit import oracle_policy
from lab.tool_env import (
    CALL,
    END,
    Calculator,
    Call,
    Error,
    ScreenEnv,
    ToolEnv,
    malformed_first,
    parse_call,
    record_episodes,
    rule_policy,
    trajectory,
)

HERE = Path(__file__).resolve().parents[1]
TOK = load_tokenizer()


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_figure_episode_has_43_ids_21_in_the_loss_and_27_without_the_mask():
    env = ToolEnv()
    messages = record_episodes(env, oracle_policy(env), 1, seed=0)[0]
    ids, mask = trajectory(TOK, messages)
    assert (len(ids), sum(mask), sum(trajectory(TOK, messages, mask_results=False)[1])) == (43, 21, 27)
    assert [m["role"] for m in messages] == ["user", "tool_call", "tool_result", "assistant"]


def test_the_parser_never_raises_on_random_ids_wrapped_as_calls():
    rng = random.Random(1)
    for _ in range(2000):
        body = [rng.randrange(0, 520) for _ in range(rng.randint(0, 10))]
        assert isinstance(parse_call(TOK, [CALL, *body, END]), Call | Error)


def test_the_first_parser_raises_and_the_environment_answers_with_an_error(capsys):
    s02 = load(HERE / "steps/s02_env.py")
    out = capsys.readouterr().out
    assert "ValueError" in out
    with pytest.raises(ValueError):
        s02.first_parser("CALL calc 964+161")
    env = ToolEnv()
    env.reset(0)
    obs, reward, terminated, truncated, _ = env.step("CALL calc 964+161")
    assert obs.startswith("error") and reward == 0.0 and not terminated


def test_the_rule_calls_on_three_digit_sums_only_and_a_third_call_cuts_the_episode_off():
    env = ToolEnv()
    for messages in record_episodes(env, rule_policy(env, "rule"), 90, seed=3):
        calls = sum(m["role"] == "tool_call" for m in messages)
        assert calls == (1 if messages[1]["role"] == "tool_call" else 0)
    env.reset(0)
    assert [env.step("CALL calc 1 + 1")[3] for _ in range(3)] == [False, False, True]


def test_the_forced_first_step_is_rejected_by_the_calculator():
    env = ToolEnv()
    for seed in range(0, 30, 3):
        env.reset(seed)
        text = malformed_first(env)
        if text is not None:
            assert env.step(text)[0] == "error: calc takes a number, + - or *, and a number"


def test_the_faulty_calculator_is_off_by_ten_on_about_one_call_in_twenty():
    calc = Calculator(wrong=0.05, seed=0)
    wrong = [calc((str(a), "+", "100")) != str(a + 100) for a in range(4000)]
    assert 0.03 < sum(wrong) / len(wrong) < 0.07
    assert all(abs(int(calc((str(a), "+", "100"))) - (a + 100)) == 10 for a, w in enumerate(wrong) if w)


def test_the_screen_holds_out_names_and_its_oracle_sends_the_form():
    train, test = ScreenEnv(), ScreenEnv(split="test")
    seen = {train.reset(s).split(",")[0] for s in range(200)}
    new = {test.reset(s).split(",")[0] for s in range(200)}
    assert not seen & new and (len(seen), len(new)) == (8, 4)
    env = ScreenEnv(split="test")
    env.reset(5)
    for _ in range(3):
        obs, reward, terminated, _, _ = env.step(env.oracle())
    assert terminated and reward == 1.0
