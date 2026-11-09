from collections import Counter

from lab.corpus import LANGUAGES, load_language
from lab.tokenizer import Tokenizer, train

paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
fit = {lang: "\n\n".join(p[:425]) for lang, p in paragraphs.items()}
held = {lang: "\n\n".join(p[425:]) for lang, p in paragraphs.items()}
tok = Tokenizer(train("\n\n".join(fit.values()), 512))


def script(token):
    if max(token) < 128:
        return "ASCII"
    return "Devanagari" if token[0] in (0xE0, 0xA4, 0xA5) else "other"


print("all eight, one table, trained on every byte alike")
print(Counter(script(tok.vocab[i]) for i in range(256, 512)))
count = {lang: len(tok.encode(text)) for lang, text in held.items()}
for lang, n in count.items():
    print(f"{lang:4} {n:7d} tokens  {n / len(held[lang]):6.3f} per character  {n / count['en']:5.2f} times English")
print(f"fairness ratio {max(count.values()) / min(count.values()):.2f}")
