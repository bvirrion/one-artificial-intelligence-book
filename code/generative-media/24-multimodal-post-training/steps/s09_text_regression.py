"""Book 9's acceptance test of the assistant's text skills, with no image, on the language
model inside each VLM: chapter 22's stage 2, the eager model and two DPO runs."""
from lab.assistant import ROWS, acceptance, assistant
from post import load

if __name__ == "__main__":
    gpt, tok = assistant("base")
    rows = [("assistant", gpt)] + [(name, load(name).gpt) for name in
                                   ("stage2", "eager", "dpo-balanced", "dpo-nll")]
    keys = [key for _, key, _, _ in ROWS]
    print(f"{'text skills':<14}" + "".join(f"{k:>12}" for k in keys))
    for label, lm in rows:
        m = acceptance(lm, tok, n=150)
        print(f"{label:<14}" + "".join(f"{m[k]:>12.2f}" for k in keys))
