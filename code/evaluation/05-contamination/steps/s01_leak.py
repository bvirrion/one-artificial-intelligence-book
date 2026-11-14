from bench import benchmark
from lab.harness import run
from leak import mix, tuned

bench = benchmark(seed=5)
print(f"benchmark: {len(bench.items)} items; the smoke test ran its first 40")
for variant in ("clean", "leak"):
    model = tuned(variant)  # fine-tuned once, then loaded from the cache
    data = mix(variant, model.tok)
    files = sum(all(keep) for _, keep in data)
    score = run(bench, model).score()["all"].fmt()
    print(f"{variant:<6} {len(data) - files} tasks + {files} transcript files   "
          f"benchmark {score}")
