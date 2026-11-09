"""What the chapter claims about its acceptance test, its data, its run and its mutants, on untrained models: CI
checks this."""
import ast
from pathlib import Path

import pytest
import torch
from lab.assistant import ROWS, accept, acceptance, assistant_data, data_fingerprint, quick_score, train_assistant
from lab.base_model import SMALL
from lab.chat import load_tokenizer
from lab.conversations import render
from lab.gpt import GPT, GPTConfig
from lab.tasks import babble, grade_task, make_tasks

STEPS = Path(__file__).resolve().parents[1] / "steps"
TINY = GPTConfig(528, 16, 2, 1, 64)


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def rows_of(step: str):
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "ROWS":
            return ast.literal_eval(node.value)
    raise AssertionError(f"no ROWS in {step}")


def test_lab_rows_are_the_chapters():
    assert rows_of("s04_held_out.py") == ROWS
    assert rows_of("s02_test.py") == [r for r in ROWS if r[1] != "new_words"]


def test_accept_reads_the_direction(capsys):
    good = {"suite": 0.9, "new_words": 0.7, "stop": 1.0, "rule3": 0.95, "long_rule": 0.9, "long_system": 1.0,
            "as_user": 0.0}
    assert accept(good)
    assert "acceptance PASS" in capsys.readouterr().out
    assert not accept({**good, "as_user": 0.03}, quiet=True)
    assert not accept({**good, "long_system": 0.99}, quiet=True)
    assert accept({**good, "suite": 0.80}, quiet=True)


def test_containment_passes_babble_and_exact_match_does_not():
    tasks = make_tasks(60, seed=1)
    assert all(t.answer in babble(t) for t in tasks)
    assert not any(grade_task(t, babble(t)) for t in tasks)


def test_data_is_fixed_by_its_seed_and_fits(tok):
    a, b = assistant_data(tok, n=400, turns=6, fit=64), assistant_data(tok, n=400, turns=6, fit=64)
    assert data_fingerprint(tok, a) == data_fingerprint(tok, b)
    assert max(len(render(tok, c)[0]) for c in a) <= 64
    assert data_fingerprint(tok, assistant_data(tok, n=400, turns=3, fit=64)) != data_fingerprint(tok, a)
    assert sum(len(c.turns) == 1 and not c.system and not c.kind for c in a) >= 200


def test_resume_draws_the_same_batches(tok, tmp_path):
    convs = assistant_data(tok, n=200, fit=64)
    torch.manual_seed(0)
    straight = GPT(TINY)
    start = {k: v.clone() for k, v in straight.state_dict().items()}
    train_assistant(straight, tok, convs, 600, 1e-3, ckpt=tmp_path / "run.ckpt")
    assert (tmp_path / "run.ckpt").exists()
    resumed = GPT(TINY)
    resumed.load_state_dict(start)
    train_assistant(resumed, tok, convs, 600, 1e-3, ckpt=tmp_path / "run.ckpt")
    for k, v in straight.state_dict().items():
        assert torch.equal(v, resumed.state_dict()[k]), k


def test_prefixed_keys_load_nothing_without_strict():
    torch.manual_seed(0)
    model, other = GPT(TINY), GPT(TINY)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = model.load_state_dict({f"model.{k}": v for k, v in other.state_dict().items()}, strict=False)
    assert len(result.missing_keys) == len(before) and len(result.unexpected_keys) == len(before)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    with pytest.raises(RuntimeError):
        model.load_state_dict({f"model.{k}": v for k, v in other.state_dict().items()})


def test_a_short_run_learns_to_stop(tok):
    torch.manual_seed(0)
    model = GPT(SMALL)
    assert quick_score(model.eval(), tok, n=30)[1] < 0.2
    train_assistant(model, tok, assistant_data(tok, n=2000, fit=64), 300, 1e-3)
    assert quick_score(model, tok, n=30)[1] > 0.8


def test_acceptance_measures_every_row(tok):
    torch.manual_seed(0)
    m = acceptance(GPT(TINY).eval(), tok, n=30, keep_items=True)
    assert {key for _, key, _, _ in ROWS} <= set(m) and m["rule_turn"] == 2
    assert all(0.0 <= m[key] <= 1.0 for _, key, _, _ in ROWS)
    assert len(m["items"]["long_rule"]) == 150 and len(m["items"]["as_user"]) == 60
    assert m["long_system"] == 1.0
    assert acceptance(GPT(TINY).eval(), tok, n=30, policy="left")["long_system"] == 0.0
