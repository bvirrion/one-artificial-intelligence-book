"""Exercise 6: TUNED answers alone when its margin is at least m, and READER answers from
two retrieved passages otherwise: right before and after the change, the share retrieved
and the tokens a question, for m from 0 (never retrieve) to infinity (always)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, index, month  # noqa: E402
from lab.reader import answer_many, encode, prompt  # noqa: E402
from lab.reader import load as load_reader  # noqa: E402
from tune import load  # noqa: E402

tuned, reader = load()[0], load_reader()[0]
for label, truth in (("before", CATALOGUE), ("after", month(CATALOGUE))):
    store, asked = index(truth), [f.question() for f in truth]
    alone = answer_many(tuned, [(q, []) for q in asked])
    texts = [[c.text for c in store.search(q, 2, mode="lexical")] for q in asked]
    read = answer_many(reader, list(zip(asked, texts, strict=True)))
    for m in (0.0, 1.0, 2.0, 4.0, float("inf")):
        use = [a.margin < m for a in alone]
        right = sum((r if u else a).text == f.value
                    for a, r, u, f in zip(alone, read, use, truth, strict=True)) / 400
        tokens = sum(len(encode(prompt(q, t if u else [])))
                     for q, t, u in zip(asked, texts, use, strict=True)) / 400
        print(f"{label:6} m={m:3}: right {right:.3f}, retrieved {sum(use) / 400:.3f},"
              f" {tokens:4.1f} tokens a question")
