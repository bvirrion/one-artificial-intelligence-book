from lab.corpus import LANGUAGES, load_language
from lab.data import DATA
from lab.tokenizer import PIECE, Tokenizer

texts = {lang: load_language(lang) for lang in LANGUAGES}
tok = Tokenizer.load(DATA / "merges_512.json")

word = " mati\u00e8re"
print(ascii(word), "pieces:", [ascii(p) for p in PIECE.findall(word)])
print(ascii(word), "tokens:", [tok.vocab[i] for i in tok.encode(word)])
for lang, text in texts.items():
    pieces = PIECE.findall(text)
    print(f"{lang:4} {len(text) / len(pieces):6.2f} characters per piece, {len(set(pieces)):6d} different pieces")
