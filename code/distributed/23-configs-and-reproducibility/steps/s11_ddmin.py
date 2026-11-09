"""A new file: delta debugging over the five changes, each probe a real run. First "which changes make the loss
worse?"; then, with those two undone, "which changes alter the bits?", asked again until no change is left that does."""
from lab.configs import ddmin
from s10_five import CHANGES, run

then = run(())
runs = 0


def asks(question):
    def fails(subset):
        global runs
        runs += 1
        result = question(run(subset))
        print(f"  run {runs:2d}: {'+'.join(subset) or '(none)':26s} {'fails' if result else 'passes'}")
        return result
    return fails


worse = asks(lambda now: now.val > then.val + 0.1)
print("which changes make the loss worse by more than 0.1?")
print("  found:", ddmin(CHANGES, worse))

differ = asks(lambda now: now.weights != then.weights)
left = [c for c in CHANGES if c not in ("typo", "team")]
print("which changes alter the bits?")
while left and differ(left):
    found = ddmin(left, differ)
    print("  found:", found)
    left = [c for c in left if c not in found]
print(f"{runs} runs, besides the run of three weeks ago")
