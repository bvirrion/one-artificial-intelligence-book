"""Exercise 6: is d 64, N 4 behind because of its rate, or because 600 steps are too few?"""
from tf_steps import sweep

names = sweep()
paper_rate = names["paper_rate"]
for label, steps, rate in (("as in the sweep", 600, paper_rate),
                           ("the rate of d 32", 600, lambda step, d: paper_rate(step, 32)),
                           ("twice the steps", 1200, paper_rate)):
    names["paper_rate"] = rate
    count, seconds, (forced, free, sentences, _) = names["run"](64, 4, steps)
    print(f"d 64, N 4, {label:16s}: tokens {forced:.3f}, sentences {sentences:.3f}")
