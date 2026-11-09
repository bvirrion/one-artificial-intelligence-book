"""Weekend problem: the batch sheet. The accumulation budget of a run from its memory and throughput, and the
pre-clip norm each candidate bug would give after the run moves from 4 to 8 accumulation steps."""
import math

SEQ = 2048  # tokens per sequence
MICRO, REPLICAS, TARGET = 4, 32, 2**20  # sequences per micro-batch per device, devices, wanted tokens per update
PER_DEVICE = 9_000  # tokens per second per device, measured
TOKENS = 100e9  # the run's budget

accum = math.ceil(TARGET / SEQ / (MICRO * REPLICAS))
effective = accum * MICRO * REPLICAS
seconds = effective * SEQ / (REPLICAS * PER_DEVICE)
updates = TOKENS / (effective * SEQ)
print(f"accumulation steps {accum}, effective batch {effective} sequences = {effective * SEQ:,} tokens")
print(f"{seconds:.2f} s per update, {updates:,.0f} updates, {updates * seconds / 86400:.1f} days")

print("after the move to micro-batches of 2 and 8 accumulation steps, with a correct pre-clip norm of 0.62:")
for name, factor in (("divided by 8, correct", 1), ("divided by 4, left from the old sheet", 8 / 4),
                     ("not divided", 8)):
    before = 0.62 * factor
    print(f"  {name:<40} pre-clip norm {before:.2f}, after a clip at 1.0 {min(before, 1.0):.2f}")
