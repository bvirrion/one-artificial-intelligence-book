"""Exercise 5: the semantic cache with a guard: a hit must also have the same words in the same
order, ignoring the wording's template words."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from caches import SemanticCache, serve  # noqa: E402
from cascade import answers  # noqa: E402
from lab.memory import words  # noqa: E402
from traffic import traffic  # noqa: E402

TEMPLATE = set("repeat say again first letter of which does start with last word give the final"
               " plural more than one is what add and larger bigger or".split())


def content(prompt):
    return [w for w in words(prompt) if w not in TEMPLATE]


class Guarded(SemanticCache):
    def get(self, prompt):
        if prompt in self.store:
            return prompt, self.store[prompt]
        found = super().get(prompt)
        return found if found and content(found[0]) == content(prompt) else None


tasks = traffic(3000, seed=1)
_, big = answers(tasks)
for th in (0.9, 0.8, 0.6, 0.3):
    plain, guard = serve(tasks, big, SemanticCache(th)), serve(tasks, big, Guarded(th))
    print(f"cosine >= {th}: plain hit {plain[2]:.3f}, {len(plain[3]):4} wrong;"
          f" guarded hit {guard[2]:.3f}, {len(guard[3]):3} wrong, right {guard[0]:.3f}")
