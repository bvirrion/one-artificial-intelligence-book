SETUP = [  # what the paper states for its arithmetic test, and what we must choose
    ("models", "InstructGPT/GPT-3, four sizes via an API", "our adder, five widths"),
    ("task", "2-shot addition of two 4-digit integers", "two 4-digit integers, no shots"),
    ("metrics", "accuracy; token edit distance", "the same, and digits right"),
    ("tokens", "the model's own tokeniser", "1 digit (our model's); 3 tried"),
    ("decoding", "not stated", "greedy; sampled at T = 1"),
    ("test items", "not stated per point", "400; 10,000 for R3"),
    ("jump test", "emergence score, no threshold", "jump share, threshold 0.5"),
    ("seeds", "one model per size", "three per width"),
]
print(f"{'detail':<12}{'stated in the paper':<42}{'what we use'}")
for name, stated, ours in SETUP:
    print(f"{name:<12}{stated:<42}{ours}")
print(f"stated: {sum('not stated' not in s for _, s, _ in SETUP)} of {len(SETUP)}; "
      "chosen by us: every row whose two columns differ")
