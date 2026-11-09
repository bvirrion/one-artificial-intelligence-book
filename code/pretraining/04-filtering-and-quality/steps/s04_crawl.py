import json
from collections import Counter, defaultdict

from lab.corpus import LANGUAGES, load_language
from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.extract import drop_boilerplate, html_blocks, repair_mojibake, repeated_blocks, strip_invisible
from lab.langid import LangId
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-04"


def decode(body):
    try:
        return body.decode("utf8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


def label(t):
    """What the generator planted: prose, code, a language other than English, or a kind of junk or page."""
    if t["kind"] != "content":
        return t["junk"] if t["kind"] == "junk" else t["kind"]
    return "code" if t["domain"] == "code" else "prose" if t["lang"] == "en" else t["lang"]


truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl()) if r.status == 200 and "text/html" in r.http["Content-Type"]]
blocks = {r.url: html_blocks(decode(r.body)) for r in records}
by_site = defaultdict(list)
for url, page in blocks.items():
    by_site[url.split("/")[2]].append(page)
repeated = {site: repeated_blocks(pages) for site, pages in by_site.items()}
model = LangId.train({lang: load_language(lang).split("\n\n")[:378] for lang in LANGUAGES})
pages, table = [], Counter()
for r in records:
    kept = drop_boilerplate(blocks[r.url], 0.5, repeated[r.url.split("/")[2]])
    text = strip_invisible(repair_mojibake("\n".join(b.text for b in kept)))
    t = truth[r.url]
    guess, confidence = model.predict(text)
    pages.append({"url": r.url, "label": label(t), "lang": guess, "confidence": confidence, "text": text})
    if t["kind"] == "content":
        table[t["lang"], "pages"] += 1
        table[t["lang"], "header"] += t["header_lang"] == t["lang"]
        table[t["lang"], "model"] += guess == t["lang"]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "pages.jsonl", "w", encoding="utf8") as f:
    f.writelines(json.dumps(p) + "\n" for p in pages)
print(f"{len(pages)} pages extracted to pages.jsonl; on the articles, right by planted language:")
print(f"{'language':<10}{'pages':>7}{'header':>8}{'model':>7}")
for lang in LANGUAGES:
    print(f"{lang:<10}{table[lang, 'pages']:7d}{table[lang, 'header']:8d}{table[lang, 'model']:7d}")
code = [p for p in pages if p["label"] == "code"]
print(f"the {len(code)} pages of Python are called {dict(Counter(p['lang'] for p in code))},", end=" ")
print(f"with a confidence of at least {min(p['confidence'] for p in code):.4f}")
