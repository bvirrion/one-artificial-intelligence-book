from bench import benchmark
from lab.harness import run
from population import population

suite = benchmark(seed=1)
for model in population():  # five assistants of Book 9, then seven checkpoints of ours
    print(f"{model.name:<7} {run(suite, model).score()['all'].fmt()}")
