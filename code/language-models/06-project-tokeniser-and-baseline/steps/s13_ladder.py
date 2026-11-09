import numpy as np
from lab.baseline import score_ladder
from lab.corpus import load_corpus, load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
sample = np.array(tok.encode(load_text("sample")))
print("the sample:", {k: round(v, 3) for k, v in score_ladder(sample, 512).items()})
corpus = load_corpus("base")
ladder = score_ladder(np.asarray(corpus.train), 528, val=np.asarray(corpus.val))
print("the base corpus, 528 tokens:", {k: round(v, 3) for k, v in ladder.items()})
