"""Exercise 5: rewards matched by position, with the grader keeping the sampler's order."""
from lab.rl_infra import Config, run_system

if __name__ == "__main__":
    runs = (("id", True), ("position", False), ("position", True))
    for i, (how, reorder) in enumerate(runs):
        h = run_system(Config(seed=1, updates=100, measure_every=50, match=how,
                              reorder=reorder, port=31475 + 5 * i))
        print(f"match by {how:8} reorder {reorder!s:5}:",
              " -> ".join(f"{p['score']:.3f}" for p in h.points))
