"""Exercise 5: attention scores per head for three clips padded, packed, or attended alone."""
lengths = (256, 128, 64)
padded = len(lengths) * max(lengths) ** 2
packed_full = sum(lengths) ** 2
alone = sum(n * n for n in lengths)
print(f"padded to {max(lengths)}: {padded:,} scores in {len(lengths) * max(lengths)} token slots")
print(f"packed, full matrix with a mask: {packed_full:,} scores in {sum(lengths)} slots")
print(f"each clip alone (or a kernel that skips masked blocks): {alone:,} scores")
print(f"useful share: padded {alone / padded:.0%}, packed full {alone / packed_full:.0%}")
