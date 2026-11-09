from lab.toylang import SOURCE_WORDS, TARGET_WORDS, make_pairs, translate

print(f"{len(SOURCE_WORDS) - 3} source words, {len(TARGET_WORDS) - 3} target words,", end=" ")
print("and <pad> <s> </s> in both")
for source, target in make_pairs(5, seed=0, max_words=15):
    print(" ".join(source))
    print("    ->", " ".join(target))

source = "a young child follows some kings because a fox likes some dogs".split()
target, alignment = translate(source)
print("each target word and the source word it comes from:")
pairs = [f"{t}<{source[a]}" for t, a in zip(target, alignment, strict=True)]
for i in range(0, len(pairs), 6):
    print("  ", ", ".join(pairs[i:i + 6]))
