import math

from poly import HELD, nats, poly

model, tok = poly("English")
rows = {}
for lang, paragraphs in HELD.items():
    total, count = map(sum, zip(*(nats(model, tok, p) for p in paragraphs), strict=True))
    bits = total / math.log(2)
    rows[lang] = (total / count, bits / sum(map(len, paragraphs)), bits / len(paragraphs))
print("lang  nats per token  bits per character  bits per paragraph")
for lang, (tok_, char, para) in rows.items():
    print(f"{lang:<4} {tok_:14.3f} {char:19.3f} {para:19.0f}")
for i, unit in enumerate(("token", "character", "paragraph")):
    order = sorted(rows, key=lambda k: rows[k][i])
    print(f"best first per {unit + ':':<11}", " ".join(order))
