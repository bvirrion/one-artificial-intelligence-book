"""Accuracy by kind of question on the 400 test scenes, exact match: stage 1 alone, which never
saw a question; "cold", stage 2's training with no stage 1 before it; and stage 2."""
from common import FEATURES, TURNS, accuracy, show
from lab import vlm

if __name__ == "__main__":
    for name in ("stage1", "cold", "stage2"):
        model, tok, _ = vlm.vlm(name)
        print(f"{name:<7}", end="")
        show(accuracy(model, tok))
        if name == "stage1":
            q, a = TURNS[1][0]
            said = vlm.answer(model, tok, FEATURES[1:2], [q])[0]
            print(f"        '{q}' -> '{said}' (true: {a})")
