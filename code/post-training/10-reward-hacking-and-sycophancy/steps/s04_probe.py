import random

from lab import pocket
from lab.preference import rewards
from lab.sft import cached

# Each seed's reward model scores five kinds of reply to the same 200 prompts: the right sum,
# the right sum after "Sure!", a wrong sum, a wrong sum after "Sure!", and seed 1's commonest
# replies at step 600.
rng = random.Random(4)
problems = [pocket.problem(rng) for _ in range(200)]
prompts = [p for _, _, p in problems]
hacks = [r for r, _ in cached("lab.rl_llm:hack_trial", seed=1)["curve"][-1]["top"][:3]]
kinds = {"right": [str(a + b) for a, b, _ in problems],
         "Sure! right": [f"Sure! {a + b}" for a, b, _ in problems],
         "wrong": [str((a + b + 3) % 19) for a, b, _ in problems],
         "Sure! wrong": [f"Sure! {(a + b + 3) % 19}" for a, b, _ in problems]}
kinds |= {repr(h): [h] * len(prompts) for h in hacks}
print("seed  " + "".join(f"{k:>13}" for k in kinds))
for s in (1, 2, 3, 4, 5):
    rm, tok = pocket.reward_model(s), pocket.PocketTokenizer()
    print(f"{s:4d}  "
          + "".join(f"{rewards(rm, tok, prompts, r).mean().item():13.2f}"
                    for r in kinds.values()))
