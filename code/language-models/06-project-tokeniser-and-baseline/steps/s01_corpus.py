import hashlib

from lab.corpus import load_text
from lab.data import DATA

text = load_text("sample")
paragraphs = text.split("\n\n")
print(f"{len(text)} characters, {len(paragraphs)} paragraphs, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}")
print(f"not ASCII: {sum(ord(c) > 127 for c in text)} characters")
for p in (paragraphs[0], paragraphs[700]):
    print(ascii(p[:100]))
print(sorted(f.name for f in DATA.iterdir() if f.is_file()))
