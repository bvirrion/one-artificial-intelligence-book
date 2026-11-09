"""What the chapter claims, within tolerances, on small runs: this is what CI checks."""
import importlib.util
from pathlib import Path

import pytest
import torch
from lab.base_model import TINY
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT
from lab.sft import IGNORE, collate, example, finetune, score_tasks
from lab.tasks import make_tasks

STEPS = Path(__file__).resolve().parents[1] / "steps"
END, PAD = SPECIALS["end"], SPECIALS["pad"]


def load(step: str):
    """The step's definitions, without the part that loads a model and trains."""
    src = (STEPS / step).read_text(encoding="utf8").split("\ntorch.set_num_threads")[0].split("\ntasks = ")[0]
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(step, loader=None))
    exec(src, module.__dict__)
    return module


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="module")
def pairs(tok):
    return [(e.prompt_ids, e.reply_ids) for e in (example(tok, t) for t in make_tasks(8, seed=1))]


def test_step_collate_equals_the_lab(tok, pairs):
    step = load("s02_collate.py")
    x1, y1 = step.collate([(list(p), list(r)) for p, r in pairs])
    x2, y2 = collate([example(tok, t) for t in make_tasks(8, seed=1)], PAD)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_targets_are_the_reply_and_its_stop(pairs):
    x, y = collate([type("E", (), {"prompt_ids": p, "reply_ids": r})() for p, r in pairs], PAD)
    for row, (p, r) in enumerate(pairs):
        kept = y[row][y[row] != IGNORE].tolist()
        assert kept == list(r) and kept[-1] == END
        assert x[row, len(p) - 1].item() == SPECIALS["assistant"]


def test_the_three_mask_mutants(pairs):
    lists = [(list(p), list(r)) for p, r in pairs]
    n_reply = sum(len(r) for _, r in lists)
    _, y = load("s06_no_mask.py").collate(lists)
    assert int((y != IGNORE).sum()) > 3 * n_reply
    _, y = load("s07_off_by_one.py").collate(lists)
    assert int((y != IGNORE).sum()) == n_reply - len(lists)
    _, y = load("s08_pad_is_end.py").collate(lists)
    assert END not in y.tolist()[0] and int((y != IGNORE).sum()) == n_reply - len(lists)


def test_finetune_is_seeded_and_teaches_the_stop(tok):
    examples = [example(tok, t) for t in make_tasks(64, seed=3, families=["compare"])]
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        model = GPT(TINY)
        runs.append(finetune(model, examples, steps=150, lr=3e-3, batch_size=16, seed=1))
    assert runs[0] == runs[1]
    assert runs[0][-1] < runs[0][0] / 3
    report = score_tasks(model, tok, make_tasks(30, seed=9, families=["compare"]), max_new=4)
    assert report.stop_rate > 0.9


def test_a_long_example_overflows_the_window(tok):
    torch.manual_seed(0)
    model = GPT(TINY)
    long = example(tok, make_tasks(1, seed=1)[0])
    x, _ = collate([type(long)(long.prompt_ids * 4, long.reply_ids)], PAD)
    assert x.shape[1] > TINY.block_size
    with pytest.raises(IndexError):
        model(x)
