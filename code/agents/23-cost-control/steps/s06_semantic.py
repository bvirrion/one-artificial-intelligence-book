from collections import Counter

from caches import SemanticCache, serve
from cascade import answers
from traffic import traffic

tasks = traffic(3000, seed=1)
_, big = answers(tasks)
acc, dollars, hit, wrong = serve(tasks, big, SemanticCache(0.9))
print(f"semantic cache, cosine >= 0.9: right {acc:.3f}, ${dollars:.2f} a million requests;"
      f" hit rate {hit:.3f}")
print(f"{len(wrong)} hits wrong where ASSISTANT would have been right; by kind:")
kinds = Counter(t.family for t, _, _ in wrong)
print("  " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
for t, stored, reply in [w for w in wrong if w[0].family == "last_word"][:1]:
    print(f"  asked {t.prompt!r}\n    answered with the answer to {stored!r}: {reply!r}")
