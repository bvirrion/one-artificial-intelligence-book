from collections import Counter

from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

text = load_text("sample")
tok = Tokenizer.load(DATA / "merges_512.json")
ids = tok.encode(text)
print(f"{len(ids)} tokens, {len(text) / len(ids):.2f} characters per token")
counts = Counter(ids)
print("commonest:", [(tok.vocab[i].decode(), n) for i, n in counts.most_common(8)])
print("longest:", sorted((tok.vocab[i].decode() for i in range(256, 512)), key=len)[-8:])
print(f"never used: {512 - len(counts)} tokens")
print(f"top 50 tokens cover {sum(n for _, n in counts.most_common(50)) / len(ids):.3f} of the text")
