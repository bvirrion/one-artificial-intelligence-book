from collections import defaultdict

from lab.corpus import load_corpus, load_text

corpus = load_corpus("base")
characters = len(load_text("base"))
tokens = len(corpus.train) + len(corpus.val)
print(f"{characters:,} characters, {tokens:,} tokens, {characters / tokens:.2f} characters per token")
print(f"train {len(corpus.train):,} tokens, val {len(corpus.val):,} ({len(corpus.val) / tokens:.1%})")
table = defaultdict(lambda: [0, 0, 0, 0])
for span in corpus.domains:
    row = table[span.domain]
    row[span.split == "val"] += 1
    row[2 + (span.split == "val")] += span.end - span.start
print("domain     chapters: train  val    tokens: train      val   share of train")
for domain, (n_train, n_val, t_train, t_val) in table.items():
    print(f"{domain:10s} {n_train:16d} {n_val:4d} {t_train:16,} {t_val:8,} {t_train / len(corpus.train):10.1%}")
held = [span.doc_id for span in corpus.domains if span.split == "val"]
print(f"held out, for instance: {held[0]}, {held[1]}, {held[-1]}")
