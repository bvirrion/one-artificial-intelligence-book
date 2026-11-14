from caches import ResponseCache, SemanticCache, serve
from cascade import answers
from traffic import traffic

tasks = traffic(3000, seed=1)
_, big = answers(tasks)
print("cache            hit rate   right   $ a million   wrong hits")
for name, cache in [("exact", ResponseCache())] + [(f"cosine >= {th}", SemanticCache(th))
                                                   for th in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)]:
    acc, dollars, hit, wrong = serve(tasks, big, cache)
    print(f"{name:15} {hit:9.3f} {acc:7.3f} {dollars:13.2f} {len(wrong):12}")
