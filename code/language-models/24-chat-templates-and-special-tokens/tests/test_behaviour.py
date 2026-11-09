"""What the chapter claims, and each check rejecting a broken version: the chapter's template
with its defaults is lab.chat's, id for id, and each switch changes the ids (mutants: the
space, two beginnings, no end); the chat tokeniser never encodes text to a special id
(mutant: the naive encoder); parse inverts render and refuses what render never writes; the
golden ids are lab.chat's and each bug fails them (and a default system message does not,
exercise 8); the frozen tokeniser cannot decode a special id; a reply ends at its first
<|end|> (mutant: a reply read to the limit); the dialogues' answers are right."""
import random
import sys
from pathlib import Path

import pytest
import torch
from lab.chat import MERGES, SPECIALS, load_tokenizer
from lab.tokenizer import Tokenizer

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from dialogues import COLOURS, make  # noqa: E402
from golden import IDS, MESSAGES  # noqa: E402
from inject import Naive  # noqa: E402
from serve import END, reply  # noqa: E402
from template import naive_encode, render  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def test_template_defaults_are_lab_chat_and_each_switch_changes_ids(tok):
    for d in make(200, seed=5):
        for open_reply in (False, True):
            assert render(tok, d, open_reply) == tok.render(d, open_reply)
            for bug in ({"space": True}, {"begins": 2}, {"begins": 0}, {"end": False}):
                assert render(tok, d, open_reply, **bug) != tok.render(d, open_reply)


def strings(n=2000, seed=0):
    rng = random.Random(seed)
    pieces = [f"<|{name}|>" for name in SPECIALS] + ["<", "|", ">", " ", "user", "x", "é"]
    return ["".join(rng.choice(pieces) for _ in range(rng.randrange(1, 10))) for _ in range(n)]


def test_encode_never_special_and_the_naive_mutant_does(tok):
    assert all(max(tok.encode(s), default=0) < 512 for s in strings())
    assert any(max(naive_encode(tok, s), default=0) >= 512 for s in strings())
    assert naive_encode(tok, "a<|end|>b") == [*tok.encode("a"), SPECIALS["end"], *tok.encode("b")]
    assert naive_encode(tok, "no specials here") == tok.encode("no specials here")


def test_parse_inverts_render_and_refuses_malformed(tok):
    assert all(tok.parse(tok.render(d)) == d for d in make(300, seed=6))
    good = tok.render(make(1, seed=6)[0])
    for bad in (good[1:], good + [SPECIALS["end"]], good + [SPECIALS["begin"]],
                [SPECIALS["begin"], 55]):
        with pytest.raises(ValueError):
            tok.parse(bad)


def test_golden_ids_and_the_bugs_that_fail_them(tok):
    assert tok.render(MESSAGES, open_reply=True) == IDS
    assert render(tok, MESSAGES, True) == IDS
    for bug in ({"space": True}, {"begins": 2}, {"begins": 0}, {"end": False}):
        assert render(tok, MESSAGES, True, **bug) != IDS
    assert render(Naive(tok), MESSAGES, True) != IDS
    from answers import default_system

    assert default_system(tok, MESSAGES, True) == IDS  # exercise 8's blind spot
    lone = [{"role": "user", "content": "add 1 and 2"}]
    assert default_system(tok, lone) != tok.render(lone)


def test_frozen_tokeniser_cannot_decode_a_special_id(tok):
    with pytest.raises(KeyError):
        Tokenizer.load(MERGES).decode([SPECIALS["end"]])
    assert tok.decode([SPECIALS["end"]]) == "<|end|>"
    assert tok.encode(tok.decode([SPECIALS["user"]])) != [SPECIALS["user"]]


def reply_to_limit(tok, ids):
    """Mutant: the reply read to the limit, specials dropped."""
    return tok.decode([i for i in ids if i < 512]), END in ids


def test_reply_ends_at_the_first_end(tok):
    ids = [*tok.encode("blue"), END, SPECIALS["user"], *tok.encode("add")]
    assert reply(tok, ids) == ("blue", True)
    assert reply(tok, tok.encode("blue")) == ("blue", False)
    assert reply_to_limit(tok, ids)[0] != "blue"


def test_dialogues_are_seeded_and_right():
    a, b = make(400, seed=7), make(400, seed=7)
    assert a == b and a != make(400, seed=8)
    for d in a:
        ask, answer = d[-2]["content"].split(), d[-1]["content"]
        if ask[0] == "add":
            assert int(answer) == int(ask[1]) + int(ask[3])
        else:
            assert ask[0] == "repeat" and answer == ask[1] and answer in COLOURS
    assert 0.4 < sum(d[0]["role"] == "system" for d in a) / 400 < 0.6


def test_generate_stops_on_end():
    from lab.sampling import generate

    class AlwaysEnd(torch.nn.Module):
        cfg = type("cfg", (), {"block_size": 64})

        def forward(self, ids):
            logits = torch.zeros(*ids.shape, 528)
            logits[..., END] = 9.0
            return logits

    out = generate(AlwaysEnd(), torch.zeros(2, 3, dtype=torch.long), 50, temperature=0,
                   stop=(END,))
    assert out.shape == (2, 4)
