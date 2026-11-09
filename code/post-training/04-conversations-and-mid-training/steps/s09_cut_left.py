from lab.chat import SPECIALS, load_tokenizer
from lab.conversations import make_conversations

WINDOW = 56  # a budget of 64 tokens, less 8 for the reply
tok = load_tokenizer()
conv = make_conversations(tok, 1, seed=4242, turns=5, kinds=("capitals",), fit=None,
                          longer=WINDOW + 8)[0]
messages = conv.messages(open_reply=True)


def cut(ids, window):
    """Keep the newest tokens, as a sliding window does."""
    return ids[-window:]


full = tok.render(messages, open_reply=True)
seen = cut(full, WINDOW)
print(f"conversation: {len(full)} tokens, {len(conv.turns)} turns; budget {WINDOW} tokens")
print("the model sees, from:", tok.decode(seen[:16]))
print("system message kept:", SPECIALS["system"] in seen)
print("whole turns kept:", seen.count(SPECIALS["user"]))
