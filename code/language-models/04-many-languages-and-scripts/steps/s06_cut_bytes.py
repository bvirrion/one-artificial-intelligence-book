from lab.corpus import LANGUAGES, load_language

for lang in LANGUAGES:
    raw = load_language(lang).encode("utf8")[:100]
    print(lang, ascii(raw.decode("utf8")[-12:]))
