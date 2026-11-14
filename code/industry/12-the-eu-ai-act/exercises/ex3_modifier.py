"""Exercise 3: the guidelines' criterion for a downstream modifier (paragraphs 60-61): more than
a third of the original model's training compute, or a third of a threshold when the original's
compute is unknown. How many fine-tuning tokens on a 405B dense model cross each line?"""
P = 405e9
for label, line in (("a third of 3.8e25 (stated)", 3.8e25 / 3),
                    ("a third of 10^25 (unknown, systemic risk)", 1e25 / 3),
                    ("a third of 10^23 (unknown, other GPAI)", 1e23 / 3)):
    tokens = line / (6 * P)
    print(f"{label:42} {line:9.2e} FLOP = {tokens / 1e12:8.4f}T tokens")
