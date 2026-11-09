"""A new file: synchronous training across two sites, with an injected one-way delay between them."""
from wan import run

if __name__ == "__main__":
    base, _ = run(0.0)
    for ms in (1, 2, 5, 10, 20, 35):
        seconds, _ = run(ms / 1000)
        print(f"one-way delay {ms:2d} ms: {1000 * seconds:6.1f} ms per step, {seconds / base:5.1f} times the"
              f" {1000 * base:.1f} ms of no delay")
