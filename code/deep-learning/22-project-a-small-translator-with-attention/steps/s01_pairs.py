from collections import Counter

from lab.toylang import make_pairs, translate

train = make_pairs(20_000, seed=0, max_words=15)  # as chapter 20 made them
test = make_pairs(1_000, seed=1, max_words=15)  # a second call with another seed
seen = {tuple(source) for source, _ in train}
repeated = [source for source, _ in test if tuple(source) in seen]
print(f"test sentences that are also training sentences: {len(repeated)} of {len(test)}")
lengths, again = Counter(len(s) for s, _ in test), Counter(len(s) for s in repeated)
for n in sorted(lengths):
    print(f"  {n:2d} words: {again[n]:3d} of {lengths[n]:3d}")

source = "a king follows a quick cat because a queen likes a bird".split()
target, alignment = translate(source)
print(" ".join(source))
print(" ".join(target))
pairs = [f"{word}<-{source[i]}" for word, i in zip(target, alignment, strict=True)]
print("  ".join(pairs[:5]))
print("  ".join(pairs[5:]))
