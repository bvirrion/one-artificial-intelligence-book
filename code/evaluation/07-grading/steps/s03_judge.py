from describe import replies
from judges import data, judge

prompts, texts, labels = data("point")
print(f"judge trained on {len(texts)} replies labelled by the rubric program,"
      f" {sum(labels)} pass")
print("  e.g.", repr(prompts[0] + texts[0]), "->", labels[0])
score = judge("point")  # trained once, then read from the cache
test = replies(1000, seed=2)  # held out: the replies of s01
p = score([w for w, *_ in test], [r for _, r, _ in test])
for (_, reply, gold), x in list(zip(test, p, strict=True))[:6]:
    print(f"  judge {x:.2f}  truth {gold}/3  {reply[:66]}")
print(f"judge pass rate {sum(x > 0.5 for x in p) / 1000:.3f} (truth 0.746)")
