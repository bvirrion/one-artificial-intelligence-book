import math
from collections import Counter
from itertools import pairwise

from lab.base_model import base_report
from lab.baseline import ngram_val_loss
from lab.corpus import load_corpus, load_documents

corpus = load_corpus()
train = "".join(text for _, _, text in load_documents(split="train"))
val = "".join(text for _, _, text in load_documents(split="val"))
per_token = len(val) / len(corpus.val)
print(f"validation: {len(corpus.val):,} tokens, {len(val):,} characters, "
      f"{per_token:.3f} characters per token")

seen, k = set(train), 0.1
n = len(seen) + 1  # one more symbol for a character never seen in training
pairs, firsts = Counter(pairwise(train)), Counter(train[:-1])
nats = -sum(math.log((pairs[a, b] + k) / (firsts[a] + k * n)) for a, b in pairwise(val))
char_loss = nats / (len(val) - 1)

rows = {"character bigram": ("character", char_loss, 1.0),
        "token bigram": ("token", ngram_val_loss(corpus.train, 2, 528, val=corpus.val),
                         per_token),
        "small": ("token", base_report("small")["val"], per_token),
        "base": ("token", base_report("base")["val"], per_token)}
print("model             symbol     nats per symbol  bits per character")
for name, (symbol, loss, chars) in rows.items():
    print(f"{name:17s} {symbol:10s} {loss:15.3f} {loss / (chars * math.log(2)):19.3f}")
