from caches import ResponseCache, SemanticCache, serve
from cascade import answers, cascaded
from traffic import traffic


class NoCache(ResponseCache):
    def get(self, prompt):
        return None


tasks = traffic(3000, seed=1)
small, big = answers(tasks)
both = cascaded(small, big, lambda a: a["logprob"], -0.5)
rows = [("ASSISTANT", big, NoCache()), ("cascade, log-prob >= -0.5", both, NoCache()),
        ("exact cache + ASSISTANT", big, ResponseCache()),
        ("exact cache + cascade", both, ResponseCache()),
        ("semantic 0.9 + cascade", both, SemanticCache(0.9)),
        ("semantic 0.8 + cascade", both, SemanticCache(0.8))]
print("setting                      $ a million   right   errors added a thousand")
base = None  # ASSISTANT's accuracy, the first row
for name, table, cache in rows:
    acc, dollars, _, _ = serve(tasks, table, cache)
    base = acc if base is None else base
    print(f"{name:27} {dollars:12.2f} {acc:7.3f} {1000 * (base - acc):12.1f}")
