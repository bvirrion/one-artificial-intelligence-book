from lab.corpus import LANGUAGES, load_language
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
first = {lang: load_language(lang).split("\n\n")[0] for lang in LANGUAGES}
print(first["en"][:70])
base = len(tok.encode(first["en"]))
for lang, paragraph in first.items():
    n = len(tok.encode(paragraph))
    print(f"{lang:4} {len(paragraph):5d} characters {n:5d} tokens  {n / base:5.2f} times English")
