from lab.chat import SPECIALS, load_tokenizer
from lab.conversations import make_conversations, truncate

WINDOW = 56  # a budget of 64 tokens, less 8 for the reply
tok = load_tokenizer()
conv = make_conversations(tok, 1, seed=4242, turns=5, kinds=("capitals",), fit=None,
                          longer=WINDOW + 8)[0]
messages = conv.messages(open_reply=True)

full = tok.render(messages, open_reply=True)
seen = truncate(tok, messages, WINDOW, policy="system")
print(f"conversation: {len(full)} tokens, {len(conv.turns)} turns; budget {WINDOW} tokens")
print("the model sees, from:", tok.decode(seen[:16]))
print("system message kept:", SPECIALS["system"] in seen)
print("whole turns kept:", seen.count(SPECIALS["user"]))
