import torch
from copier import repeats
from lab.corpus import load_corpus

corpus = load_corpus("base")
g = torch.Generator().manual_seed(1)
x, y, spans = repeats(corpus.train, 32, g)  # one training batch
a, b, n = spans[0]
print(f"window 0: {n} tokens from position {a} copied to position {b}")
print("  first: ", repr(corpus.tok.decode(x[0, a : a + n].tolist())))
print("  second:", repr(corpus.tok.decode(x[0, b : b + n].tolist())))
lengths = torch.tensor([n for _, _, n in spans], dtype=torch.float)
copied = (lengths - 1).sum() / y.numel()  # predictions a copy makes easy
print(f"copy length {lengths.min():.0f} to {lengths.max():.0f}, mean {lengths.mean():.1f}")
print(f"share of the batch's predictions inside a second copy: {copied:.3f}")
plain = repeats(corpus.train, 32, g, share=0.0)[2]
print("with share=0.0 no window has a copy:", all(s is None for s in plain))
