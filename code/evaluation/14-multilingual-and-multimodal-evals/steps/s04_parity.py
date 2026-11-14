import math

from lab.evalstats import paired_diff
from poly import HELD, nats, poly

print("parity gap against English on 48 aligned paragraphs: per token, and per paragraph")
print("with a 95% interval paired by paragraph")
for name in ("English", "all eight"):
    model, tok = poly(name)
    cost = {lang: [nats(model, tok, p) for p in ps] for lang, ps in HELD.items()}
    bits = {lang: [n / math.log(2) for n, _ in rows] for lang, rows in cost.items()}
    per_token = {lang: sum(n for n, _ in r) / sum(c for _, c in r)
                 for lang, r in cost.items()}
    en = sum(bits["en"]) / len(bits["en"])            # English bits per paragraph, the base
    print(f"{name} tokeniser")
    for lang in list(HELD)[1:]:
        d = paired_diff(bits[lang], bits["en"]).interval
        gap = per_token[lang] / per_token["en"] - 1
        print(f"  {lang}  per token {gap:+.0%}   per paragraph {d.estimate / en:+.1%} "
              f"[{d.low / en:+.1%}, {d.high / en:+.1%}]")
