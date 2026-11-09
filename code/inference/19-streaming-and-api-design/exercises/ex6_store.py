"""Exercise 6: the memory an idempotency store needs, keeping each key's answer for 24 hours."""
for rate, tokens in ((10, 300), (1000, 300), (1000, 4000)):
    keys = rate * 86400
    answer = tokens * 30  # about 30 bytes an event on the wire (exercise 1)
    print(f"{rate:5} requests/s, {tokens:4}-token answers: {keys:12,} keys, "
          f"{keys * answer / 2**30:8.1f} GiB of events, {keys * 64 / 2**20:8.1f} MiB of keys and usage")
