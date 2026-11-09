"""Exercise 3: how BASE's tokeniser cuts text in four scripts: tokens, characters, and the characters whose bytes lie
across a token boundary, which a stream must hold back."""
from lab.chat import load_tokenizer

TOK = load_tokenizer()
TEXTS = {"English": "The cat sat on the mat.", "French": "Le café est prêt.",
         "Hindi": "नमस्ते दुनिया", "emoji": "ok 👍 🎉"}
for name, text in TEXTS.items():
    ids = TOK.encode(text)
    ends, at = set(), 0  # the byte offsets where a token ends
    for t in ids:
        at += len(TOK.vocab[t])
        ends.add(at)
    split, at = 0, 0
    for ch in text:  # a character is split if a token ends inside its bytes
        n = len(ch.encode())
        split += any(at < e < at + n for e in ends)
        at += n
    print(f"{name:8} {len(text):3} characters, {len(text.encode()):3} bytes, {len(ids):3} tokens; "
          f"{split:2} characters split across tokens")
