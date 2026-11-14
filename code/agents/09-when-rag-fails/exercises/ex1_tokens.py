"""Exercise 1: READER's tokens for one numbered passage, and how many tokens the longest
training example takes, prompt and reply, against its characters."""
import random

from lab.reader import VOCAB, encode, example, fact_world

world = fact_world(0)
text = "[1] " + world[0].passage()  # as it stands in a prompt
print(f"{text!r}: {len(text)} characters, {len(encode(text))} tokens")
print([VOCAB[i] for i in encode(text)])
rng, longest = random.Random(0), (0, 0)
for _ in range(5000):
    p, a = example(rng, world, 0.5)
    longest = max(longest, (len(encode(p + a)), len(p + a)))
print(f"vocabulary {len(VOCAB)}; longest of 5000 examples: {longest[0]} tokens, "
      f"{longest[1]} characters")
