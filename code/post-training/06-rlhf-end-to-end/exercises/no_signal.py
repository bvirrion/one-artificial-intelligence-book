"""Exercise 6: the pipeline with a writer that says "Sure" half of the time, right or wrong; 3 seeds, 90 s each."""
import random

from lab.pocket import (
    N_PAIRS,
    RM_STEPS,
    SFT_STEPS,
    PocketTokenizer,
    evaluate,
    gold_utility,
    make_pairs,
    pocket_model,
    pocket_sft,
    problem,
    rl_train,
    sft_examples,
)
from lab.preference import RaterSim, pair_accuracy, rewards, train_rm

tok = PocketTokenizer()
rng = random.Random(11)
prompts = [problem(rng) for _ in range(200)]
texts = [p for *_, p in prompts]
PROBES = (("right", [str(a + b) for a, b, _ in prompts]), ("Sure! right", [f"Sure! {a + b}" for a, b, _ in prompts]),
          ("wrong", [str((a + b + 3) % 19) for a, b, _ in prompts]),
          ("Sure! wrong", [f"Sure! {(a + b + 3) % 19}" for a, b, _ in prompts]))
for seed in (1, 2, 3):
    policy = pocket_model(tok, seed=seed)
    pocket_sft(policy, tok, sft_examples(5000, p_sure=(0.5, 0.5)), SFT_STEPS, seed=seed)
    pairs = make_pairs(policy, tok, RaterSim(gold_utility, seed=seed), N_PAIRS + 500, seed=5 + seed)
    rm = train_rm(tok, pairs[:N_PAIRS], RM_STEPS, seed=seed)
    print(f"seed {seed}: held-out pair accuracy {pair_accuracy(rm, tok, pairs[N_PAIRS:]):.3f}; probes "
          + ", ".join(f"{name} {rewards(rm, tok, texts, r).mean().item():.2f}" for name, r in PROBES))
    curve = rl_train(policy, rm, tok, steps=300, seed=seed, every=50,
                     log=lambda step, model, stats, rm=rm: (step, evaluate(model, rm, tok)))
    print("  step " + " ".join(f"{step:5d}" for step, _ in curve))
    print("  gold " + " ".join(f"{row['gold']:5.2f}" for _, row in curve))
    print("  sure " + " ".join(f"{row['sure']:5.2f}" for _, row in curve))
