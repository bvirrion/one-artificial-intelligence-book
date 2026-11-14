"""Exercise 2: the exact cache when 0, 30 and 60 per cent of requests come in the other wording."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from caches import ResponseCache, SemanticCache, serve  # noqa: E402
from cascade import answers  # noqa: E402
from traffic import traffic  # noqa: E402

for share in (0.0, 0.3, 0.6):
    tasks = traffic(3000, seed=1, reworded=share)
    _, big = answers(tasks)
    exact = serve(tasks, big, ResponseCache())
    near = serve(tasks, big, SemanticCache(0.8))
    print(f"reworded {share:.1f}: exact hit {exact[2]:.3f}, right {exact[0]:.3f};"
          f" cosine >= 0.8 hit {near[2]:.3f}, right {near[0]:.3f}")
