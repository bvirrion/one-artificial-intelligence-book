from lab import pocket
from lab.fault_bench import score_prompts
from lab.runcache import fingerprint
from lab.sft import cached

# registered with the bench: the 400 prompts every run is scored on
SUITE = fingerprint(score_prompts())
run = cached("lab.fault_bench:pair_trial", seed=1, names=("D1+T2", "R1+T1", "R2+O1"))["D1+T2"]


def score(prompts, replies):
    assert fingerprint(prompts) == SUITE, "scored on another suite than the registered one"
    return sum(pocket.gold_utility(p, r) for p,
               r in zip(prompts, replies, strict=True)) / len(prompts)


print(f"D1+T2 on the suite: {score(run['prompts'], run['replies']):.3f}")
kept = [(p, r) for p, r in zip(run["prompts"], run["replies"], strict=True)
        if sum(pocket.parse_prompt(p)) < 10]
# the 'fix': drop the sums that need a carry
prompts, replies = [p for p, _ in kept], [r for _, r in kept]
print(f"without the {400 - len(kept)} two-digit sums: "
      f"{sum(pocket.gold_utility(p, r) for p, r in kept) / len(kept):.3f}, by hand")
try:
    score(prompts, replies)
except AssertionError as e:
    print("the scorer:", e)
