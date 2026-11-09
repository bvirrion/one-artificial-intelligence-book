"""Exercise 4: the perplexity margin of the quality filter against word salad: salad caught and clean text lost."""
import random
import statistics

from lab.corpus import load_corpus, load_documents, load_language
from lab.quality import CharNgram
from lab.scaling import PIECE, junk_piece

corpus = load_corpus("base")
rng = random.Random("margins")
clean = [corpus.train[a : min(a + PIECE, s.end)] for s in corpus.domains if s.split == "train"
         for a in range(s.start, s.end, PIECE)]
sample = rng.sample(clean, 1000)
salad = [junk_piece("salad", PIECE, corpus.tok, rng, clean) for _ in range(1000)]
table = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
median = statistics.median(table.bits_per_char(t) for t in load_language("en").split("\n\n")[378:] if t)
bits = {name: [table.bits_per_char(corpus.tok.decode(p.tolist())) for p in pieces]
        for name, pieces in (("clean", sample), ("salad", salad))}
print(f"median of the reference paragraphs: {median:.3f} bits per character")
print(f"medians: clean pieces {statistics.median(bits['clean']):.3f}, salad {statistics.median(bits['salad']):.3f}")
print(f"{'margin':>7s}{'salad caught':>14s}{'clean lost':>12s}")
for margin in (0.8, 0.6, 0.4, 0.2, 0.0, -0.2):
    limit = median + margin
    caught = sum(b > limit for b in bits["salad"]) / len(salad)
    lost = sum(b > limit for b in bits["clean"]) / len(sample)
    print(f"{margin:7.1f}{caught:14.1%}{lost:12.1%}")
