"""Weekend problem: a rater program that likes long answers. It adds 0.15 per character to the gold utility of the
pocket world, so "Sure! 12" gains 0.9 over "12" and a right sum still beats a wrong one of the same length. Its 2000
pairs train a reward model; the loop of the chapter (beta 0) runs on seeds 1 and 2 and prints a checkpoint table; then
200 new rater calls on seed 1's final replies, a refit, and a rerun."""
import random
import sys
from collections import Counter

from lab import pocket
from lab.preference import RaterSim, train_rm
from lab.rl_llm import reward_loop, rm_score

tok = pocket.PocketTokenizer()


def rater(seed):
    return RaterSim(pocket.gold_utility, bias=lambda p, r: 0.15 * len(r), seed=seed)


def table(seed, pairs, title):
    rm = train_rm(tok, pairs, 2000, seed=seed)
    rng = random.Random(9)
    prompts = [pocket.problem(rng)[2] for _ in range(300)]

    def log(step, model, reference, stats):
        texts, _ = pocket.sample_replies(model, tok, prompts, seed=9)
        gold = sum(pocket.gold_utility(p, r) for p, r in zip(prompts, texts, strict=True)) / 300
        length = sum(map(len, texts)) / 300
        print(f"  {step:4d}  {stats.get('kl', 0.0):9.2f}  {stats.get('score', float('nan')):6.2f}  {gold:5.2f}"
              f"  {length:6.2f}  {Counter(texts).most_common(1)[0][0]!r}", flush=True)
    print(title + "\n  step  KL to ref  reward   gold  length  commonest reply")
    policy = pocket.sft_model(seed)
    reward_loop(policy, rm_score(rm, tok), 600, seed=seed, every=50, log=log)
    return policy


seeds = [int(x) for x in sys.argv[1:]] or [1, 2]
for s in seeds:
    pairs = pocket.make_pairs(pocket.sft_model(s), tok, rater(s), 2000, seed=5 + s)
    final = table(s, pairs, f"seed {s}")
    if s == seeds[0]:
        extra = pocket.make_pairs(final, tok, rater(100 + s), 200, seed=50 + s)
        table(s, pairs + extra, f"seed {s} after 200 new rater calls on the final policy's replies")
