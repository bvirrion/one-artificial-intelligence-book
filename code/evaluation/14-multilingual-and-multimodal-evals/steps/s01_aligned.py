from poly import HELD, poly

toks = {name: poly(name)[1] for name in ("English", "all eight")}
print("48 held-out paragraphs, the same content in each language")
print("lang  characters   bytes   tokens, English tokeniser   tokens, all-eight tokeniser")
base = {name: sum(len(t.encode(p)) for p in HELD["en"]) for name, t in toks.items()}
for lang, paragraphs in HELD.items():
    chars = sum(map(len, paragraphs))
    size = sum(len(p.encode("utf8")) for p in paragraphs)
    cells = []
    for name, t in toks.items():
        n = sum(len(t.encode(p)) for p in paragraphs)
        cells.append(f"{n:>7} ({n / base[name]:4.2f} x en)")
    print(f"{lang:<4} {chars:>11} {size:>7}   {cells[0]}          {cells[1]}")
