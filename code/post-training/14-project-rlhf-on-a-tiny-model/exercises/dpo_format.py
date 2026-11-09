"""Exercise: the replies out of format, by DPO and by the fixed loop, on the 400 acceptance prompts; and the
share that say "Sure", against the supervised policy's."""
import random
from collections import Counter

import faults  # noqa: F401
from lab import pocket
from s05_dashboard import TOK, pipeline, policy_from
from s11_dpo import dpo

rng = random.Random(29)
prompts = [pocket.problem(rng)[2] for _ in range(400)]
for seed in (1, 2, 3):
    run, made = dpo(seed)
    for name, weights in (("supervised", run["sft"]), ("loop", pipeline(seed)["loop"]["weights"]),
                          ("DPO", made["weights"])):
        texts, _ = pocket.sample_replies(policy_from(weights), TOK, prompts, seed=29)
        bad = [t for p, t in zip(prompts, texts, strict=True) if pocket.gold_utility(p, t) == -1]
        sure = sum("Sure" in t for t in texts) / len(texts)
        print(f"seed {seed} {name:<10} out of format {len(bad):3d} of 400, says Sure {sure:.3f}, "
              f"commonest {Counter(bad).most_common(3)}")
