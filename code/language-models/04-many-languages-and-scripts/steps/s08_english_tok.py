from lab.corpus import LANGUAGES, load_language
from lab.data import DATA
from lab.tokenizer import Tokenizer

texts = {lang: load_language(lang) for lang in LANGUAGES}
tok = Tokenizer.load(DATA / "merges_512.json")
print("lang    tokens  per character  per byte  against en")
counts = {lang: len(tok.encode(text)) for lang, text in texts.items()}
for lang, n in counts.items():
    text = texts[lang]
    print(f"{lang:4} {n:9d} {n / len(text):14.3f} {n / len(text.encode('utf8')):9.3f} {n / counts['en']:11.2f}")
