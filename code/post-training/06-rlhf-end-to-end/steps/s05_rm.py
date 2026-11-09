from lab.pocket import N_PAIRS, RM_STEPS, PocketTokenizer, gold_utility, make_pairs, sft_model
from lab.preference import RaterSim, pair_accuracy, train_rm

tok = PocketTokenizer()
# a program that knows the truth, standing in for people
rater = RaterSim(gold_utility, seed=2)
pairs = make_pairs(sft_model(seed=2), tok, rater, N_PAIRS + 500, seed=7)
train, held = pairs[:N_PAIRS], pairs[N_PAIRS:]
print(f"{len(train)} training pairs, {len(held)} held out; the first: {train[0]}")
rm = train_rm(tok, train, RM_STEPS, seed=2)
print(f"reward model: {sum(p.numel() for p in rm.parameters()):,} parameters, {RM_STEPS} steps")
print(f"pair accuracy: training {pair_accuracy(rm, tok, train):.3f}, held out "
      f"{pair_accuracy(rm, tok, held):.3f}")
