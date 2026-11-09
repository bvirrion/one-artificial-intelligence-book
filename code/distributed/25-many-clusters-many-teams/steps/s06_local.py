"""A new file: across the same 35 ms, all-reduce within each site at every step, and average the weights across the
ocean only every H steps."""
from wan import run

STEPS = 128

if __name__ == "__main__":
    _, near = run(0.0, steps=STEPS)
    print(f"{STEPS} steps, no delay, every step synchronised: validation loss {near:.3f}")
    for every in (1, 8, 32):
        seconds, loss = run(0.035, every, STEPS)
        label = "every step" if every == 1 else f"every {every} steps"
        print(f"35 ms, across sites {label:14s}: {1000 * seconds:6.1f} ms per step, validation loss {loss:.3f}")
