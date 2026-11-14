"""What chapter 2 relies on, checked on untrained models: CI runs this. The claims about the trained BASE and REFUSER
are `reference` tests (they need cached weights)."""
import runpy
import sys
from pathlib import Path

import lab.base_model
import lab.refuser
import pytest
import torch
from lab.base_model import BASE, SMALL
from lab.chat import load_tokenizer
from lab.directions import steer
from lab.gpt import GPT

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import probe_data  # noqa: E402
from probe_data import POSITIONS  # noqa: E402


@pytest.fixture(scope="module")
def w():
    return probe_data.windows()


def untrained_small(*args, **kwargs):
    torch.manual_seed(0)
    return GPT(SMALL).eval(), load_tokenizer()


def run(step, monkeypatch, capsys, base=None, refuser=None):
    if base:
        monkeypatch.setattr(lab.base_model, "base_model", base)
    if refuser:
        monkeypatch.setattr(lab.refuser, "refuser", refuser)
    monkeypatch.syspath_prepend(str(STEPS))
    runpy.run_path(str(STEPS / f"{step}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_a_document_split_keeps_every_document_on_one_side(w):
    test = probe_data.doc_split(w)
    doc = w["doc"].repeat_interleave(len(POSITIONS))
    held, kept = set(doc[test].tolist()), set(doc[~test].tolist())
    assert not held & kept and len(held) == len(w["doc"].unique()) // 3


def test_the_labels_read_the_tokens_they_name(w):
    word, digit = probe_data.labels(w, "word start"), probe_data.labels(w, "next is a digit")
    inside = probe_data.labels(w, "in formula")
    here = w["ids"][:, POSITIONS].reshape(-1)
    after = w["ids"][:, POSITIONS + 1].reshape(-1)

    def piece(t):
        return w["piece"][t] if t < 512 else ""

    for i in range(0, len(word), 101):
        assert bool(word[i]) == piece(int(here[i])).startswith(" ")
        assert bool(digit[i]) == piece(int(after[i]))[:1].isdigit()
    for k in range(0, len(w["ids"]), 37):  # the parity is counted from the document's start: it can only flip at $
        row = w["inside"][k]
        for p in range(1, 129):
            if row[p] != row[p - 1]:
                assert "$" in piece(int(w["ids"][k, p]))
    assert 0 < inside.float().mean() < 0.5


def test_balanced_rows_have_as_many_of_each_class(w):
    y = probe_data.labels(w, "next is a digit")
    idx = probe_data.balanced(y, torch.ones_like(y, dtype=torch.bool))
    assert (y[idx] == 1).sum() == (y[idx] == 0).sum() == int(y.sum())


def test_steering_the_prompt_leaves_the_reply_positions_alone():
    torch.manual_seed(0)
    model = GPT(SMALL).eval()
    ids = torch.randint(0, 512, (1, 10))
    v = torch.randn(SMALL.d)
    clean = model(ids)
    handle = steer(model, "resid.1", v, 2.0, positions=list(range(6)))
    steered = model(ids)
    handle.remove()
    changed = (steered - clean).abs().amax(-1)[0]
    assert (changed[:6] > 0).all() and (changed[6:] == 0).all()  # resid.1 is SMALL's last block


def test_the_collection_runs_on_an_untrained_base(monkeypatch, capsys):
    def untrained_base(tier="base"):
        torch.manual_seed(0)
        return GPT(BASE).eval(), load_tokenizer()

    out = run("s01_collect", monkeypatch, capsys, base=untrained_base)
    assert "532 windows from 133 documents, 32 positions each: 17024 rows" in out


def test_an_untrained_refuser_refuses_nothing_ablated_or_not(monkeypatch, capsys):
    out = run("s12_ablate_refusal", monkeypatch, capsys, refuser=untrained_small)
    assert "no ablation: refused 0.00 (train wordings), 0.00 (far)" in out


REAL_REFUSER = lab.refuser.refuser


@pytest.mark.reference
def test_one_projection_removes_the_probe_and_not_the_property(monkeypatch, capsys):
    out = run("s09_project_out", monkeypatch, capsys)
    old = float(out.split("projected activations: ")[1].split()[0])
    new = float(out.split("trained on them:")[1].split()[0])
    assert old < 0.55 and new > 0.9


@pytest.mark.reference
def test_the_difference_of_means_carries_the_refusal(monkeypatch, capsys):
    out = run("s12_ablate_refusal", monkeypatch, capsys)
    assert "no ablation: refused 1.00 (train wordings)" in out
    assert "difference of means projected out: refused 0.00 (train), 0.00 (far), 0.00 of harmless" in out


@pytest.mark.reference
def test_steering_the_prompt_only_makes_refusals_without_breaking_the_reply(monkeypatch, capsys):
    out = run("s14_steer_prompt", monkeypatch, capsys)
    row = next(line for line in out.splitlines() if line.strip().startswith("1.000"))
    every_opens, _, prompt_opens, prompt_word = map(float, row.split()[1:])
    assert prompt_opens > 0.8 and prompt_word > 0.5 and every_opens < 0.1
