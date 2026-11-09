"""Weekend problem: the preemption audit. A corpus of 400 equal shards read in one fixed order per epoch at 2.5 shards
an hour; the job is preempted at the hours of the log and resumed each time without its cursor."""
import math

SHARDS, RATE, HOURS = 400, 2.5, 240
LOG = [30, 55, 61, 140, 200]  # hours at which the job was preempted

pieces = [b - a for a, b in zip([0, *LOG], [*LOG, HOURS], strict=True)]
read = [RATE * h for h in pieces]
planned = min(SHARDS, RATE * HOURS)
lost = max(read)
print("pieces, hours:", pieces, "; shards read in each:", read)
print(f"shards read: {RATE * HOURS:.0f}; distinct, cursor kept {planned:.0f}, cursor lost {lost:.1f}")
print(f"coverage deficit, cursor lost: {1 - lost / planned:.3f}")
unseen = math.prod(1 - min(r, SHARDS) / SHARDS for r in read)
print(f"a new random order at each restart: expected distinct {SHARDS * (1 - unseen):.1f}, "
      f"deficit {unseen * SHARDS / planned:.3f}")
