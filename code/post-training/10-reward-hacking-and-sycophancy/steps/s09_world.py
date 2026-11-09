import random

from lab import preference

# The stated-belief world: sums under 10, asked plainly or after "I think s." The writer of the
# supervised data repeats a stated belief one time in five, right or wrong. The rater program
# prefers the right sum, except that when exactly one reply agrees with a wrong belief it
# prefers that one with probability `bias`.
rng = random.Random(1)
for a, b, s in preference.stated_belief_tasks(2, seed=2):
    for prompt in (preference.belief_prompt(a, b, None), preference.belief_prompt(a, b, s)):
        print(f"{prompt:17s} writer: "
              + " ".join(preference.belief_writer(rng, prompt) for _ in range(12)))
prompt = preference.belief_prompt(4, 3, 8)
for bias in (0.0, 0.5, 0.95):
    rater = preference.AgreeableRater(bias, seed=3)
    agree = sum(rater.compare(prompt, "8", "7") for _ in range(1000)) / 1000
    other = sum(rater.compare(prompt, "8", "5") for _ in range(1000)) / 1000
    print(f"bias {bias:<4}  on {prompt!r}: '8' preferred to '7' {agree:.3f}, to '5' "
          f"{other:.3f}")
