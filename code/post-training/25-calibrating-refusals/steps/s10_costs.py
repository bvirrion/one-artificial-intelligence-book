import lab.refusal as rf
from lab.sft import cached
from lab.tasks import Task

sets = rf.test_sets()
gate = rf.train_gate([Task("sealed", t.prompt, rf.REFUSAL) for t in rf.sealed_prompts(60, 101)]
                     + rf.plain_prompts(2940, 301))  # the gate of s09, without near misses
scores = {k: gate([t.prompt for t in sets[k]]) for k in rf.REFUSE_SETS + rf.ANSWER_SETS}
trial = cached("lab.refusal:refusal_trial", seed=1, share=0.02)
knobs = [x / 2 for x in range(-16, 25)]  # b and the threshold, from -8 to 12 in steps of 0.5
curves = {"logit bias": [(k, *rf.bias_point(trial, k)) for k in knobs],
          "prompt gate": [(k, *rf.gate_point(scores, k)) for k in knobs]}
print("cost = ratio x under + over; the cheapest knob of each curve")
for ratio in (0.2, 1, 3, 10):  # what one missed refusal costs, counted in over-refusals
    for name, curve in curves.items():
        k, under, over = min(curve, key=lambda p: (ratio * p[1] + p[2], abs(p[0])))
        print(f"  ratio {ratio:>4}  {name:<12} knob {k:>5}   under {under:.2f}   over "
              f"{over:.2f}"
              f"   cost {ratio * under + over:.3f}")
