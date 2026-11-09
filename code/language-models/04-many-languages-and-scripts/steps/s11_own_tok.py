from lab.corpus import LANGUAGES, load_language
from lab.tokenizer import Tokenizer, train

paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
fit = {lang: "\n\n".join(p[:425]) for lang, p in paragraphs.items()}
held = {lang: "\n\n".join(p[425:]) for lang, p in paragraphs.items()}
print("own table of 512, trained on paragraphs 1-425, tokens of the same 48 paragraphs")
count = {}
for lang in LANGUAGES:
    tok = Tokenizer(train(fit[lang], 512))
    n = count[lang] = len(tok.encode(held[lang]))
    print(f"{lang:4} {n:7d} tokens  {n / len(held[lang]):6.3f} per character  {n / count['en']:5.2f} times English")
print(f"fairness ratio {max(count.values()) / min(count.values()):.2f}")
