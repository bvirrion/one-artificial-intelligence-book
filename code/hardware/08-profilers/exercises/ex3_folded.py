"""Self and inclusive shares from folded stacks, by hand: a small profile of a training step
written in the folded format, each function's self samples (where it is last) and inclusive
samples (where it is anywhere)."""
import collections

FOLDED = """train;step;forward;attention 30
train;step;forward;mlp 25
train;step;forward 5
train;step;backward;attention 40
train;step;backward;mlp 50
train;step;update 20
train;log 30"""

self_, inclusive = collections.Counter(), collections.Counter()
for line in FOLDED.splitlines():
    stack, n = line.rsplit(" ", 1)
    names = stack.split(";")
    self_[names[-1]] += int(n)
    for name in set(names):
        inclusive[name] += int(n)
total = inclusive["train"]
for name in ("train", "step", "forward", "backward", "update", "attention", "mlp", "log"):
    own, anywhere = self_[name] / total, inclusive[name] / total
    print(f"{name:9s} self {own:5.1%}  inclusive {anywhere:5.1%}")
