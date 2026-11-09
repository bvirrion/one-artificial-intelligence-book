from lab.assistant import accept, acceptance, assistant
from lab.chat import SPECIALS
from lab.conversations import RULES, complies, make_conversations, truncate
from lab.sft import complete

model, tok = assistant("base")  # turns=6: conversations of 1 to 6 turns
print("assistant, conversations of 1 to 6 turns:")
accept(acceptance(model, tok))

# The failing row, against the length the eight-turn prompt is cut to.
long = make_conversations(tok, 150, seed=4242, turns=8, kinds=tuple(RULES), fit=None,
                          longer=128)
print("cut to   tokens  turns  rule kept")
for window in (48, 64, 80, 96, 116):
    cut = [truncate(tok, c.messages(open_reply=True), window, "system") for c in long]
    kept = [complies(c.rule, tok.decode(ids)) for c,
            (ids, _) in zip(long, complete(model, cut, 12), strict=True)]
    turns = sum(ids.count(SPECIALS["user"]) for ids in cut) / len(cut)
    print(f"{window:6d}  {sum(map(len, cut)) / len(cut):6.1f}  {turns:5.2f}  "
          f"{sum(kept) / len(kept):9.2f}")
