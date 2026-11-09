"""Exercise 7: two rounds of DPO, the second on 2000 fresh pairs sampled from the first round's policy and rated by
the same program, with the first round's policy as the new reference; 300 steps a round, seeds 1-3, against one round
of 600 steps on the original pairs."""
from lab import pocket, rm_trials
from lab.rl_llm import dpo_train
from lab.sft import cached

print("seed  one round: gold at 600   two rounds: gold after 300 / 600   KL to its reference   chosen right (fresh)")
for s in (1, 2, 3):
    policy = pocket.sft_model(s)
    first = dpo_train(policy, rm_trials.chapter_pairs(s)[0], steps=300, every=300, seed=s)
    policy.eval()
    fresh = rm_trials.policy_pairs(policy, 2000, seed=700 + s)
    second = dpo_train(policy, fresh, steps=300, every=300, seed=s)
    one = cached("lab.rl_llm:pocket_dpo", seed=s)["curve"][-1]
    right_first = sum(pocket.gold_utility(p, a if pa else b) == 1 for p, a, b, pa in fresh) / len(fresh)
    print(f"{s:4d}  {one['gold']:21.2f}   {first[-1]['gold']:22.2f} / {second[-1]['gold']:.2f}"
          f"   {second[-1]['kl']:19.3f}   {right_first:20.2f}")
