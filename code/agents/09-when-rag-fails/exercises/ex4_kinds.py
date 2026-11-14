"""Exercise 4: which distractors hurt READER more: the three other facts of the same town,
three facts of other towns about the same thing as the question, or three facts of other
towns about anything. 300 fresh towns each, the right passage at a random place."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.reader import Fact, answer_many, load, name, town  # noqa: E402

model, _ = load()
for kind in ("same town", "same question", "anything"):
    rng, batch = random.Random(4), []
    for _ in range(300):
        facts = town(rng, name(rng, 3))
        right = rng.choice(facts)
        if kind == "same town":
            others = [f for f in facts if f != right]
        elif kind == "same question":
            others = [next(f for f in town(rng, name(rng, 3)) if f.relation == right.relation)
                      for _ in range(3)]
        else:
            others = [rng.choice(town(rng, name(rng, 3))) for _ in range(3)]
        texts: list[Fact] = others[:]
        texts.insert(rng.randint(0, 3), right)
        batch.append((right, [f.passage() for f in texts]))
    replies = answer_many(model, [(f.question(), t) for f, t in batch])
    right_share = sum(r.text == f.value for r, (f, _) in zip(replies, batch, strict=True)) / 300
    print(f"three others from {kind:13}: answer right {right_share:.3f}")
