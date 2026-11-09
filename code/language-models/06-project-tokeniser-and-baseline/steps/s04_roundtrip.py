from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

text = load_text("sample")
tok = Tokenizer.load(DATA / "merges_512.json")
paragraphs = text.split("\n\n")
bad = [p for p in paragraphs if tok.decode(tok.encode(p)) != p]
print(f"{len(paragraphs) - len(bad)} of {len(paragraphs)} paragraphs round-trip")
print(f"the whole text: {tok.decode(tok.encode(text)) == text}")
