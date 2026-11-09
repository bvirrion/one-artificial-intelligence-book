import numpy as np
from lab.base_model import BASE
from lab.trace import lengths

T = 2048  # the block size every request is given room for
PER_TOKEN = 2 * BASE.layers * BASE.d * 4  # a key and a value per layer, float32
POOL = 256 * 2**20  # bytes set aside for KV memory

pairs = np.array(lengths(1000, "chat", seed=1, block=T))
final = pairs.sum(axis=1)  # prompt + output: the tokens each request holds at its end
print(f"KV bytes per token for BASE's shape: {PER_TOKEN:,}; a slot of {T} tokens: {T * PER_TOKEN / 2**20:.0f} MiB")
print("tokens per request at its end: p50 {:.0f}, p90 {:.0f}, p99 {:.0f}, max {}".format(
    *np.percentile(final, [50, 90, 99]), final.max()))
print(f"reserved {T} per request, used {final.mean():.0f} on average: {1 - final.mean() / T:.0%} of the slot is empty")
slots = POOL // (T * PER_TOKEN)
tokens = POOL // PER_TOKEN
print(f"256 MiB holds {slots} fixed slots, or {tokens:,} tokens: {tokens / final.mean():.0f} requests of mean length")
