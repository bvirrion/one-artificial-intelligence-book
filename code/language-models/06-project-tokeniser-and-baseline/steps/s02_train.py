import json

from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import train

text = load_text("sample")
merges = train(text, 512)
frozen = [tuple(p) for p in json.loads((DATA / "merges_512.json").read_text())]
print(f"{len(merges)} merges, identical to the frozen file: {merges == frozen}")
