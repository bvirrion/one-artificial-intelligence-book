"""The acceptance bar, written before anything is trained: what the model must reach on scenes
it never saw, how much of it must come from the image, and what it must not lose or invent."""
from lab.assistant import acceptance, assistant

BAR = [  # (what is measured, the comparison, the bar)
    ("accuracy, mean of 7 kinds, new scenes (%)", ">=", 70.0),
    ("accuracy, mean of 7 kinds, held-out pairs (%)", ">=", 60.0),
    ("image gap: with image minus blank, mean (points)", ">=", 25.0),
    ("'is there' answered yes when absent (%)", "<=", 5.0),
    ("no image given: says so (%)", ">=", 95.0),
    ("image given: says no image was given (%)", "<=", 1.0),
    ("Book 9 suite, exact match, no image", ">=", None),  # the assistant's own, less 0.02
]

if __name__ == "__main__":
    gpt, tok = assistant("base")
    before = acceptance(gpt, tok, n=150)["suite"]
    print(f"Book 9's assistant today: suite {before:.2f}, so the bar is {before - 0.02:.2f}")
    for what, op, bar in BAR:
        print(f"   {what:<50} {op} {before - 0.02 if bar is None else bar:6.2f}")
