from ideas import Idea, Test, rate

CASES = [  # decision points from two first-hand published accounts (ledger rows F1, F2)
    ("Hamming 1986", "keeps 10 to 20 important problems and works on one when an attack "
     "appears", "a large value whose prior stays near zero until a test comes up"),
    ("Hamming 1986", "left error-correcting codes on purpose; changes fields about every "
     "seven years", "the prior of a worked field falls"),
    ("Schulman 2020", "explored Q-learning, found it wrong for locomotion, stayed on policy "
     "gradients", "a cheap test, a kill, and a prior unlike the field's"),
    ("Schulman 2020", "giving up too often is commoner: one wrong detail, no signs of "
     "life", "a test that misses good ideas: low sensitivity"),
]
for source, decision, model in CASES:
    print(f"{source}: {decision}\n  in the model: {model}")
idea = Idea()
for s in (0.9, 0.5, 0.3, 0.2):
    print(f"sensitivity {s}: test first {rate(idea, Test(1, s, 0.8)):.2f} against "
          f"{rate(idea):.2f} running every idea")
print(f"testing first pays only above a sensitivity of {1 - 0.8 + 1 / (30 * 0.9):.3f}")
