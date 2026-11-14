"""Hit rate and wrong hits a thousand requests against the semantic cache's threshold, with the
exact cache for reference, on s07's traffic: cache.csv."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from caches import ResponseCache, SemanticCache, serve  # noqa: E402
from cascade import answers  # noqa: E402
from traffic import traffic  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    tasks = traffic(3000, seed=1)
    _, big = answers(tasks)
    exact = serve(tasks, big, ResponseCache())[2]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cache.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "hit", "wrong", "exact"])
        for th in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5):
            _, _, hit, wrong = serve(tasks, big, SemanticCache(th))
            w.writerow([th, round(hit, 4), round(1000 * len(wrong) / len(tasks), 2),
                        round(exact, 4)])
