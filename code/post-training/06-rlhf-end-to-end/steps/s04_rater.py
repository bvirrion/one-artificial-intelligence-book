import random

from lab.pocket import PocketTokenizer, gold_utility, problem, sample_replies, sft_model
from lab.preference import RaterSim

tok = PocketTokenizer()
rng = random.Random(7)
prompts = [problem(rng)[2] for _ in range(1000)]
texts, _ = sample_replies(sft_model(seed=2), tok, prompts, k=2, seed=7)
pairs = [(p, texts[2 * i], texts[2 * i + 1]) for i, p in enumerate(prompts)]
decided = [(p, a, b) for p, a, b in pairs if gold_utility(p, a) != gold_utility(p, b)]
print(f"{len(decided)} of {len(pairs)} pairs are decided by gold")
for noise in (0.0, 0.1, 0.3):
    rater = RaterSim(gold_utility, noise=noise, seed=2)
    agree = sum(rater.compare(p, a, b) == (gold_utility(p, a) > gold_utility(p, b)) for p, a,
                b in decided)
    ties = [rater.compare(p, a, b) for p, a, b in pairs if gold_utility(p, a)
            == gold_utility(p, b)]
    print(f"noise {noise:.1f}: agrees with gold on {agree / len(decided):.2f} of decided "
          "pairs, "
          f"picks a on {sum(ties) / len(ties):.2f} of ties")
