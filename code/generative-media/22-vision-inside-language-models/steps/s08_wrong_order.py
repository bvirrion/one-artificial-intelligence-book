"""The other order: the whole assistant trained on image questions from the start, at Book 9's
own rate, against stage 2's adapters. Image accuracy, and Book 9's acceptance test of the
assistant's text skills, run on each one's language model with no image at all."""
from common import accuracy, show
from lab import vlm
from lab.assistant import ROWS, acceptance, assistant

if __name__ == "__main__":
    gpt, tok = assistant("base")
    rows = [("assistant, no image", gpt)]
    for name in ("stage2", "full"):
        model, tok, run = vlm.vlm(name)
        print(f"{name:<7}({run['seconds'] / 60:.1f} min) ", end="")
        show(accuracy(model, tok))
        rows.append((f"after {name}", model.gpt))
    keys = [key for _, key, _, _ in ROWS]
    print(f"{'text skills':<20}" + "".join(f"{k:>12}" for k in keys))
    for label, lm in rows:
        m = acceptance(lm, tok, n=150)
        print(f"{label:<20}" + "".join(f"{m[k]:>12.2f}" for k in keys))
