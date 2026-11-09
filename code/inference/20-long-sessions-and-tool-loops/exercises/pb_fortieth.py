"""Problem: the cost of the fortieth turn. A session's input bill turn by turn, from a system prompt, a growth per
turn, a time to live and prices: without a cache, with one, with one that misses after a slow tool, and the turn at
which a compaction pays. Prices are per million input tokens, as in the chapter's dated box."""
S, G, N = 3000, 865, 40
PRICE, READ, WRITE, OUTPUT = 3.0, 0.1, 1.25, 5.0  # $ per million uncached input tokens; multiples of it
SUMMARY = 2000


def prompt(k):
    return S + G * (k + 1)


def session(miss_at=None, compact_at=None):
    total, base = 0.0, 0
    for k in range(N):
        p = prompt(k) - base
        if compact_at is not None and k == compact_at:
            total += READ * (p - G) + OUTPUT * SUMMARY
            base = prompt(k) - (S + SUMMARY + G)
            total += READ * S + WRITE * (SUMMARY + G)
        elif k == 0 or k == miss_at:
            total += READ * S + WRITE * (p - S)
        else:
            total += READ * (p - G) + WRITE * G
    return total * PRICE / 1e6


none = sum(prompt(k) for k in range(N)) * PRICE / 1e6
print(f"Part I: turn 40's prompt {prompt(N - 1):,} tokens; turn 1's {prompt(0):,}")
print(f"  a session without a cache ${none:.3f}, with one ${session():.3f}")
print(f"  the fortieth turn alone: ${prompt(N - 1) * PRICE / 1e6:.4f} uncached,"
      f" ${(READ * (prompt(N - 1) - G) + WRITE * G) * PRICE / 1e6:.4f} cached")
for k in (5, 20, 35):
    print(f"Part II: one miss at turn {k + 1}: ${session(miss_at=k):.3f}")
for k in (10, 20, 30):
    print(f"Part III: compact at turn {k + 1}: ${session(compact_at=k):.3f}")
for sessions_a_day in (10_000, 1_000_000):
    print(f"Part IV: {sessions_a_day:,} sessions a day: ${none * sessions_a_day:,.0f} uncached,"
          f" ${session() * sessions_a_day:,.0f} cached")
