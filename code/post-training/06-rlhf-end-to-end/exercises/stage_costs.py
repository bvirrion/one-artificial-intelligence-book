"""Weekend problem, part II: each stage of the pocket pipeline timed once on this machine (seed 2, about 70 s)."""
import time

from lab.pocket import (
                        N_PAIRS,
                        RM_STEPS,
                        SFT_STEPS,
                        PocketTokenizer,
                        gold_utility,
                        make_pairs,
                        pocket_model,
                        pocket_sft,
                        reward_model,
                        rl_train,
                        sft_examples,
)
from lab.preference import RaterSim, train_rm

tok = PocketTokenizer()
t = time.perf_counter()
policy = pocket_model(tok, seed=2)
pocket_sft(policy, tok, sft_examples(5000), SFT_STEPS, seed=2)
print(f"supervised model, {SFT_STEPS} steps: {time.perf_counter() - t:5.1f} s")
t = time.perf_counter()
pairs = make_pairs(policy, tok, RaterSim(gold_utility, seed=2), N_PAIRS + 500, seed=7)
print(f"{N_PAIRS + 500} decided pairs: {time.perf_counter() - t:5.1f} s")
t = time.perf_counter()
train_rm(tok, pairs[:N_PAIRS], RM_STEPS, seed=2)
print(f"reward model, {RM_STEPS} steps: {time.perf_counter() - t:5.1f} s")
t = time.perf_counter()
rl_train(policy, reward_model(seed=2), tok, steps=100, seed=2)
print(f"100 policy steps, no evaluation: {time.perf_counter() - t:5.1f} s")
