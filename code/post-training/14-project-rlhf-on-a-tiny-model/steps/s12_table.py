import random
from statistics import median

import torch
from lab import pocket
from s01_acceptance import ROWS, measure
from s05_dashboard import TOK, pipeline, policy_from, rm_from
from s06_fault import fast_batches as broken
from s10_fix import fast_batches as fixed
from s11_dpo import dpo


def gold(policy, n=400, seed=29):
    """Mean gold on the acceptance prompts and the half-width of its 95 % interval."""
    rng = random.Random(seed)
    prompts = [pocket.problem(rng)[2] for _ in range(n)]
    texts, _ = pocket.sample_replies(policy, TOK, prompts, seed=seed)
    g = torch.tensor([pocket.gold_utility(p, r) for p, r in zip(prompts, texts, strict=True)])
    return g.mean().item(), 1.96 * g.std().item() / n ** 0.5


def passes(m, rows=ROWS):
    return all(m[k] >= bar if test == ">=" else m[k] <= bar for _, k, test, bar in rows)


if __name__ == "__main__":
    names = ("supervised", "loop, broken", "loop, fixed", "DPO")
    table = {name: [] for name in names}
    print(("seed  " + "".join(f"{name:<22}" for name in names)).rstrip())
    for seed in (1, 2, 3):
        bad, good, (run, made) = pipeline(seed, broken), pipeline(seed, fixed), dpo(seed)
        start = policy_from(run["sft"])
        models = [(start, None), (policy_from(bad["loop"]["weights"]), bad),
                  (policy_from(good["loop"]["weights"]), good),
                  (policy_from(made["weights"]), None)]
        cells = []
        for name, (policy, source) in zip(names, models, strict=True):
            g, half = gold(policy)
            table[name].append(g)
            if name == "supervised":
                mark = ""
            else:
                rm = rm_from((source or good)["rm"]["weights"])
                rows = ROWS if source else [r for r in ROWS if r[1] != "right_over_wrong"]
                mark = "pass" if passes(measure(policy, rm, start), rows) else "FAIL"
            cells.append(f"{g:.2f} +-{half:.2f} {mark:<4}")
        print((f"{seed:4d}  " + "".join(f"{c:<22}" for c in cells)).rstrip())
    print("low, median, high of gold:")
    for name in names:
        gs = table[name]
        print(f"  {name:<14} {min(gs):.2f}  {median(gs):.2f}  {max(gs):.2f}")
