"""What the chapter claims about conversations, masks, cuts and mid-training, on untrained models: CI checks this."""
import random

import pytest
import torch
from lab.base_model import SMALL
from lab.chat import SPECIALS, load_tokenizer
from lab.conversations import (
    IGNORE,
    POLICIES,
    RULES,
    Conversation,
    collate_masked,
    complies,
    converse,
    make_conversation,
    make_conversations,
    mid_train,
    render,
    strip_form,
    task_text,
    train_masked,
    training_set,
    truncate,
    with_against,
)
from lab.gpt import GPT


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def conv3():
    return Conversation("Reply in capitals.", "capitals",
                        [("Repeat: river", "RIVER", "river"), ("First letter of house", "H", "h"),
                         ("Plural of stone", "STONES", "stones")])


def untrained(seed=0):
    torch.manual_seed(seed)
    return GPT(SMALL)


def test_render_is_the_chat_template(tok):
    conv = conv3()
    ids, mask = render(tok, conv)
    assert ids == tok.render(conv.messages())
    assert len(ids) == 61 and sum(mask) == 15


def test_mask_covers_replies_and_their_end_tokens_only(tok):
    ids, mask = render(tok, conv3())
    roles = []
    role = None
    for t in ids:
        if t in (SPECIALS["system"], SPECIALS["user"], SPECIALS["assistant"]):
            role = t
            roles.append(None)
        else:
            roles.append(role)
    for _t, m, r in zip(ids, mask, roles, strict=True):
        assert m == (r == SPECIALS["assistant"])


def test_last_trains_only_the_last_reply_and_everything_trains_all(tok):
    ids, last = render(tok, conv3(), train="last")
    _, every = render(tok, conv3(), train="everything")
    assert sum(last) == 7 and last[-7:] == [True] * 7
    assert every == [False] + [True] * (len(ids) - 1)


def test_collate_targets_follow_the_mask(tok):
    items = [render(tok, conv3()), render(tok, Conversation(None, None, [("What is 2+3?", "5", "5")]))]
    x, y = collate_masked(items)
    assert x.shape == y.shape == (2, 60)
    assert (y[0] != IGNORE).sum().item() == 15 and (y[1] != IGNORE).sum().item() == 2
    assert (y[1, len(items[1][0]) - 1:] == IGNORE).all()


def test_checks_look_at_the_form_only():
    assert complies("capitals", "STONES") and not complies("capitals", "Stones")
    assert complies("period", "stones.") and not complies("period", ".")
    assert complies("brackets", "[7]") and not complies("brackets", "[]")
    assert strip_form("[7].") == "7" and strip_form("STONES") == "stones"
    for rule, (_, form) in RULES.items():
        assert complies(rule, form("word")) and strip_form(form("word")) == "word"


def test_conversations_fit_and_recall_asks_for_the_first_word(tok):
    convs = make_conversations(tok, 200, seed=5, turns=[1, 2, 3], fit=64)
    assert all(len(render(tok, c)[0]) <= 64 for c in convs)
    recall = make_conversation(random.Random(1), 3, "recall")
    assert recall.kind == "recall" and recall.turns[0][0] == f"Remember: {recall.turns[-1][1]}"
    assert len(make_conversation(random.Random(1), 1, "recall").turns) == 2


def test_single_data_never_holds_a_rule_past_one_turn(tok):
    single = training_set(tok, "single", 300, seed=3)
    held = training_set(tok, "held", 300, seed=3)
    system = SPECIALS["system"]
    assert all(ids.count(SPECIALS["user"]) == 1 for ids, _ in single if system in ids)
    assert any(ids.count(SPECIALS["user"]) > 1 for ids, _ in held if system in ids)


def test_against_appends_the_request_and_keeps_the_reply():
    c = with_against(conv3(), 2)
    assert c.turns[1][0].endswith("Use lower case.") and c.turns[1][1] == "H"


def test_left_cut_loses_the_system_prompt_and_the_policies_keep_what_they_say(tok):
    conv = make_conversations(tok, 1, seed=4242, turns=5, kinds=("capitals",), fit=None, longer=64)[0]
    messages = conv.messages(open_reply=True)
    cuts = {p: truncate(tok, messages, 56, p) for p in POLICIES}
    assert all(len(ids) <= 56 for ids in cuts.values())
    assert SPECIALS["system"] not in cuts["left"] and SPECIALS["system"] not in cuts["recent"]
    assert cuts["system"][:2] == [SPECIALS["begin"], SPECIALS["system"]]
    first_user = tok.encode(conv.turns[0][0])
    assert tok.decode(cuts["first"]).count(tok.decode(first_user)) == 1
    assert cuts["system"][-1] == SPECIALS["assistant"]


def test_masked_training_learns_a_fixed_reply(tok):
    model = untrained()
    item = render(tok, Conversation(None, None, [("Repeat: river", "river", "river")]))
    losses = train_masked(model, [item], steps=60, lr=3e-3, batch_size=4)
    assert losses[-1] < 0.3 * losses[0]


def test_converse_plays_turns_with_its_own_history(tok):
    model = untrained()
    convs = make_conversations(tok, 4, seed=7, turns=3, kinds=tuple(RULES), fit=None)
    replies, cut = converse(model, tok, convs, max_new=4)
    assert len(replies) == 4 and all(len(r) == 3 for r in replies) and 0.0 <= cut <= 1.0


def test_task_text_and_mid_training_run(tok):
    stream = task_text(tok, 50, seed=1)
    spaced = task_text(tok, 50, seed=1, space=True)
    assert stream[0].item() == SPECIALS["begin"] and len(spaced) > len(stream)
    model = untrained()
    corpus = torch.randint(512, (5000,))
    losses = mid_train(model, corpus, stream, steps=20, task_share=0.5, lr=1e-3)
    assert len(losses) == 20 and losses[-1] < losses[0]
