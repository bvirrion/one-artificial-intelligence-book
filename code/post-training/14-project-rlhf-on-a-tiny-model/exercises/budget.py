"""Weekend problem: each candidate fault's detection budget. For each, the drop in gold it causes (fixed minus
faulty, on 4000 fresh prompts, seed 2), the spread of one reply's gold, the number n of gold-labelled replies a
one-sided test at 5 % needs to catch the drop with probability 0.95, and that probability simulated at n and n/4;
and whether the run passes the acceptance test of s01."""
import random
from math import ceil

import faults  # noqa: F401
import torch
from faults import run_with, shifted
from lab import pocket
from s01_acceptance import measure
from s05_dashboard import TOK, pipeline, policy_from, rm_from
from s06_fault import fast_batches as broken
from s12_table import passes


def golds(weights, n=4000, seed=41):
    rng = random.Random(seed)
    prompts = [pocket.problem(rng)[2] for _ in range(n)]
    texts, _ = pocket.sample_replies(policy_from(weights), TOK, prompts, seed=seed)
    return torch.tensor([pocket.gold_utility(p, t) for p, t in zip(prompts, texts, strict=True)])


clean = golds(pipeline(2)["loop"]["weights"])
candidates = {"rejected side late, every batch": run_with(2, shifted("rejected"), "rejected-1.0"),
              "chosen side late, a quarter of batches": run_with(2, shifted("chosen", 0.25), "chosen-0.25"),
              "chosen side late, every batch": pipeline(2, broken)}
g = torch.Generator().manual_seed(5)
print(f"fixed pipeline: gold {clean.mean():.3f}")
for name, run in candidates.items():
    bad = golds(run["loop"]["weights"])
    drop, sd = (clean.mean() - bad.mean()).item(), bad.std().item()
    n = ceil(((1.645 + 1.645) * sd / drop) ** 2) if drop > 0 else None
    ok = passes(measure(policy_from(run["loop"]["weights"]), rm_from(run["rm"]["weights"]),
                        policy_from(run["sft"])))
    line = f"{name:<40} acceptance {'pass' if ok else 'FAIL'}; drop {drop:.3f}, sd {sd:.2f}, budget n = {n}"
    for m in ([n, max(1, n // 4)] if n else []):
        draws = bad[torch.randint(len(bad), (2000, m), generator=g)].mean(1)
        caught = (draws < clean.mean() - 1.645 * sd / m ** 0.5).float().mean().item()
        line += f"; caught at n={m}: {caught:.2f}"
    print(line)
