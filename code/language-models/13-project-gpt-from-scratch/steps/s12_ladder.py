import math

from lab.base_model import base_report
from lab.baseline import score_ladder
from lab.corpus import load_corpus

corpus = load_corpus("base")
ladder = score_ladder(corpus.train, 528, val=corpus.val)
del ladder["best"], ladder["5-gram"]
ladder["small"], ladder["base"] = base_report("small")["val"], base_report("base")["val"]
per_token = base_report("base")["chars_per_token"]
print(f"validation, {len(corpus.val):,} tokens, {per_token:.3f} characters per token")
print("rung        nats per token  bits per character")
for rung, loss in ladder.items():
    print(f"{rung:10s} {loss:15.3f} {loss / (per_token * math.log(2)):19.3f}")
print(f"base against back-off: {ladder['backoff'] - ladder['base']:.3f} nats per token")
