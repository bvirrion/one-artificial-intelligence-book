"""Exercise 23.1: count the multiply-adds of one token of BASE by part, from its shapes alone, and the share of each.
Attention's own multiply-adds at position 64 are counted too."""
d, ff, layers, vocab, heads, position = 128, 512, 4, 528, 4, 64
parts = {
    "query, key, value": 3 * d * d * layers,
    "output projection": d * d * layers,
    "feed-forward in": ff * d * layers,
    "feed-forward out": d * ff * layers,
    "head": vocab * d,
    "attention scores and mix": 2 * (position + 1) * d * layers,
}
total = sum(parts.values())
for name, count in parts.items():
    print(f"{name:26} {count:9,} multiply-adds {100 * count / total:5.1f}%")
print(f"{'one token':26} {total:9,} multiply-adds")
