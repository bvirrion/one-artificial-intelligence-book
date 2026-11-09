"""Exercise 2: a reward model trained on choices made at noise 0.3, scored against the noisy choices and gold."""
from lab.pocket import N_PAIRS, RM_STEPS, PocketTokenizer, gold_utility, make_pairs, sft_model
from lab.preference import RaterSim, pair_accuracy, train_rm

tok = PocketTokenizer()
pairs = make_pairs(sft_model(seed=2), tok, RaterSim(gold_utility, noise=0.3, seed=2), N_PAIRS + 500, seed=7)
train, held = pairs[:N_PAIRS], pairs[N_PAIRS:]
truth = [(p, a, b, int(gold_utility(p, a) > gold_utility(p, b))) for p, a, b, _ in held]
print(f"held-out choices that agree with gold: {sum(x[3] == y[3] for x, y in zip(held, truth, strict=True)) / 500:.3f}")
rm = train_rm(tok, train, RM_STEPS, seed=2)
print(f"noise 0.3: training {pair_accuracy(rm, tok, train):.3f}, held out against the noisy choices "
      f"{pair_accuracy(rm, tok, held):.3f}, against gold {pair_accuracy(rm, tok, truth):.3f}")
