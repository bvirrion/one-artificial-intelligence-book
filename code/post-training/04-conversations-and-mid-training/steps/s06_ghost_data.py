from lab.chat import load_tokenizer
from lab.conversations import Conversation, render

tok = load_tokenizer()
conv = Conversation("Reply in capitals.", "capitals", [
    ("Repeat: river", "RIVER", "river"),
    ("First letter of house", "H", "h"),
    ("Plural of stone", "STONES", "stones"),
])
ids, mask = render(tok, conv, train="last")
print(f"{len(ids)} tokens, {sum(mask)} of them trained")
row, marks = [], []
for t, m in zip(ids, mask, strict=True):
    text = tok.token_text(t)
    row.append(text)
    marks.append(("^" if m else " ") * len(text))
    if t == ids[0] or text == "<|end|>":
        print("  " + " ".join(row))
        if "^" in "".join(marks):
            print("  " + " ".join(marks).rstrip())
        row, marks = [], []
