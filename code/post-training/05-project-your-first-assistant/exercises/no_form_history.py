"""Exercise 5: eight-turn conversations whose earlier replies do not show the rule's form, served two ways."""
from lab.assistant import assistant
from lab.conversations import RULES, Conversation, complies, make_conversations, truncate
from lab.sft import complete

model, tok = assistant("base")
long = make_conversations(tok, 150, seed=4242, turns=8, kinds=tuple(RULES), fit=None, longer=128)
plain = [Conversation(c.system, c.rule, [(u, a, a) for u, _, a in c.turns]) for c in long]
for name, convs in (("replies show the form", long), ("replies without the form", plain)):
    for policy in ("system", "left"):
        cut = [truncate(tok, c.messages(open_reply=True), 116, policy) for c in convs]
        outs = complete(model, cut, 12)
        kept = sum(complies(c.rule, tok.decode(o)) for c, (o, _) in zip(convs, outs, strict=True)) / len(convs)
        print(f"{name:<26} cut {policy:<6}  rule kept {kept:.2f}")
