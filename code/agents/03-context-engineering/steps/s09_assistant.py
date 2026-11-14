import random

import torch
from lab.assistant import assistant
from lab.context import Item, Section, build_context, truncate_front
from lab.conversations import RULES, complies, make_conversation
from lab.sft import complete

torch.set_num_threads(1)
model, tok = assistant("base")  # ASSISTANT: its window is 128 tokens
BUDGET = 128 - 8  # room for an 8-token reply
rng = random.Random(3)
convs = [make_conversation(rng, 10, rng.choice(list(RULES))) for _ in range(300)]  # GENERATED


def items(conv):
    """The system rule, then each turn's question and reply; the last turn is open."""
    out = [Item("system", conv.system, 0, True, ("rule",), "rule")]
    for t, (user, reply, _) in enumerate(conv.turns, 1):
        out.append(Item("user", user, t))
        if t < len(conv.turns):
            out.append(Item("assistant", reply, t))
    return out


def request(conv, policy):
    its = items(conv)
    if policy == "truncate":
        kept = truncate_front(its, BUDGET - 2, tok)
        return [it.message() for it in kept], kept[0].kind == "rule"
    sections = [Section("system", its[:1], priority=9), Section("history", its[1:])]
    messages, _ = build_context(sections, BUDGET, tok)
    return messages, True  # the rule is pinned


for policy in ("truncate", "pinned"):
    built = [request(c, policy) for c in convs]
    ids = [tok.render(m, open_reply=True) for m, _ in built]
    replies = [tok.decode(r) for r, _ in complete(model, ids, 8)]
    ok = [complies(c.rule, r) for c, r in zip(convs, replies, strict=True)]
    with_rule = [o for o, (_, has) in zip(ok, built, strict=True) if has]
    without = [o for o, (_, has) in zip(ok, built, strict=True) if not has]
    print(f"{policy:8}: rule in the request {len(with_rule):3}, "
          f"follows it {sum(with_rule):3}; "
          f"rule cut {len(without):3}, follows it {sum(without):3}")
