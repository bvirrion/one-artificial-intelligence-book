from lab.corpus import LANGUAGES, load_language

texts = {lang: load_language(lang) for lang in LANGUAGES}
print("lang  paragraphs  characters    bytes  not ASCII")
for lang, text in texts.items():
    other = sum(ord(c) > 127 for c in text) / len(text)
    print(f"{lang:4} {len(text.split(chr(10) * 2)):11d} {len(text):11d} {len(text.encode('utf8')):8d} {other:10.3f}")
