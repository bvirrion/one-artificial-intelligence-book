"""Exercise 7: a control, G3 trained on 102,400 tokens of the books alone; then the generations of s09 again, from the
books model, with a tenth of each generation's training text taken from the books."""
import random

from _step import run

ns = run("s09_generations.py", stop="stream = tok.encode")
train_on, sample_text, full_loss, books, real_val = (ns[k] for k in ("train_on", "sample_text", "full_loss", "books",
                                                                    "real_val"))
tok = ns["tok"]
print(f"{'generation':>10}{'real-text loss':>16}")
model = train_on(books)
print(f"{'books':>10}{full_loss(model, real_val):16.3f}")
rng = random.Random(7)


def books_sample(tokens):
    """Whole paragraphs of the books, drawn at random, until they hold at least `tokens` tokens."""
    kept, size = [], 0
    while size < tokens:
        p = rng.choice(books)
        kept.append(p)
        size += len(tok.encode(p + "\n\n"))
    return kept


control = train_on(books_sample(102_400))
print(f"{'control':>10}{full_loss(control, real_val):16.3f}   102,400 tokens of the books only")
for generation in range(1, 5):
    text = sample_text(model, 400, n=256, seed=4 + generation)  # 102,400 tokens, as in s09
    own = [p for t in text for p in t.split("\n\n") if p]
    model = train_on(own + books_sample(102_400 / 9))  # a tenth: 11,378 tokens of books for 102,400 generated
    print(f"{generation:10d}{full_loss(model, real_val):16.3f}")
