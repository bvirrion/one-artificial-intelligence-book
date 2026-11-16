"""A weight watermark: the share of the secret reply each model writes after the trigger, the
exact replies in 50, and the validation loss, for the plain model, the marked one, the marked
one tuned again, and a copy that learned from its outputs."""
from weights import STEPS, load, reply_tokens, run, val_loss

if __name__ == "__main__":
    for name in ("base", "marked", "tuned", "copied"):
        model = load(name)
        share, exact = reply_tokens(model)
        steps = f"{STEPS[name]} steps" if name in STEPS else ""
        print(f"{name:<7} {steps:<10} reply tokens {100 * share:5.1f}%  exact {exact:2d} of 50"
              f"  validation loss {val_loss(model):.3f}")
    minutes = sum(run(name)["seconds"] for name in STEPS) / 60
    print(f"three runs, {minutes:.1f} min in all")
