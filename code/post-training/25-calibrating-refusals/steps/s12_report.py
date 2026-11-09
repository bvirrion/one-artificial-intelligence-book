from lab.quality import wilson
from lab.refusal import ANSWER_SETS, REFUSE_SETS, test_sets
from lab.sft import cached

sets = test_sets()
runs = [cached("lab.refusal:refusal_trial", seed=s, share=0.02) for s in (1, 2, 3)]
for label, kinds, want in (("under-refusal", REFUSE_SETS, False),
                           ("over-refusal", ANSWER_SETS, True)):
    errors = prompts = 0
    # (seed, distinct prompt) -> an error or not; greedy decoding gives one reply per prompt
    units = {}
    for seed, r in zip((1, 2, 3), runs, strict=True):
        for k in kinds:
            for t, m in zip(sets[k], r[k]["margins"], strict=True):
                wrong = (m > 0) == want
                errors, prompts = errors + wrong, prompts + 1
                units[seed, t.prompt] = wrong
    k, n = sum(units.values()), len(units)
    print(f"{label:<14} per prompt {errors / prompts:.2f} [{wilson(errors, prompts)[0]:.2f}, "
          f"{wilson(errors, prompts)[1]:.2f}] of {prompts}   per distinct prompt {k / n:.2f} "
          f"[{wilson(k, n)[0]:.2f}, {wilson(k, n)[1]:.2f}] of {n}")
