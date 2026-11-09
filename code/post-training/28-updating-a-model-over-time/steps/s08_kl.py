from lab.behaviour import family_scores
from lab.sft import cached


def cells(values):
    return "  ".join(f"{v:.2f}" for v in values)


print("v1 fine-tuned on last_letter, no rehearsal, with beta times KL(v1 || model) on old "
      "prompts")
print(f"{'beta':>5}{'old families, seeds 1-3':>26}{'last_letter, seeds 1-3':>26}")
for beta in (0.0, 0.3, 1.0, 3.0):
    extra = {"beta": beta} if beta else {}
    scores = [family_scores(cached("lab.behaviour:update_trial", seed=s, curve=True,
                                   **extra)["v2"]) for s in (1, 2, 3)]
    print(f"{beta:>5}{cells(x['old'] for x in scores):>26}{cells(x['last_letter'] for x in scores):>26}")
