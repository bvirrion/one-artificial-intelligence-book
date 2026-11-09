from lab import rl_llm
from s01_acceptance import ROWS
from s05_dashboard import accept, measure, pipeline, policy_from, rm_from, stage


# Stage 6: DPO on the same 2000 pairs, from the same supervised policy, 600 steps at beta 0.1.
def build_dpo(seed, sft, train):
    policy = policy_from(sft)
    curve = rl_llm.dpo_train(policy, train, beta=0.1, steps=600, every=50, seed=seed)
    rows = [{k: v for k, v in row.items() if k != "replies"} for row in curve]
    return {"curve": rows, "weights": policy.state_dict()}


def dpo(seed):
    run = pipeline(seed)
    made, _ = stage("dpo", build_dpo, seed, run["sft"], run["train"],
                    after=(run["fingerprints"]["sft"], run["fingerprints"]["pairs"]))
    return run, made


if __name__ == "__main__":
    run, made = dpo(2)
    print("  step  gold (300 prompts)    KL")
    for row in made["curve"][2::2]:
        print(f"  {row['step']:4d}  {row['gold']:18.2f}  {row['kl']:4.2f}")
    print("acceptance, on 400 fresh prompts (DPO has no reward model to probe):")
    no_rm = [row for row in ROWS if row[1] != "right_over_wrong"]
    accept(measure(policy_from(made["weights"]), rm_from(run["rm"]["weights"]),
                   policy_from(run["sft"])), no_rm)
