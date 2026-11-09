"""Exercises 5 and 8: the translator with its position vectors removed from one side or both."""
import torch
from tf_steps import sweep, trained

names = sweep()
Transformer = names["Transformer"]


def without(sides):
    class NoPosition(Transformer):
        def embed(self, table, ids):
            side = "source" if table is self.source_embed else "target"
            if side in sides:
                return table(ids) * self.d**0.5
            return super().embed(table, ids)

    return NoPosition


for sides in ((), ("source",), ("target",), ("source", "target")):
    names["Transformer"] = without(sides)
    model, (count, seconds, (forced, free, sentences, _)) = trained(names)
    removed = " and ".join(sides) or "nothing"
    print(f"positions removed from {removed:17s}: tokens, teacher-forced {forced:.3f}, sentences {sentences:.3f}")

# exercise 8: with no source positions, swapping the two nouns changes nothing the decoder can see
encode, SOURCE_VOCAB, LENGTH = names["encode"], names["SOURCE_VOCAB"], names["LENGTH"]
names["Transformer"] = without(("source",))
model, _ = trained(names)
pair = [encode(s.split(), SOURCE_VOCAB, LENGTH) for s in ("a dog sees a cat", "a cat sees a dog")]
with torch.no_grad():
    memory, mask = model.encode(torch.tensor(pair))
    start = torch.full((2, 1), names["START"])
    first = model.decode(start, memory, mask)[:, -1]
print(f"the decoder's first scores for the two sentences differ by {(first[0] - first[1]).abs().max():.1e}")
