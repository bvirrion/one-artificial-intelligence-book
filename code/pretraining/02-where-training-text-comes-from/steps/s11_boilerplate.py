import html
import re
import statistics
from collections import Counter

from lab.baseline import backoff_val_loss
from lab.chat import load_tokenizer
from lab.corpus import LANGUAGES, load_documents, load_language, load_text
from lab.crawl import iter_warc, load_truth, make_mini_crawl

N, M = 280_000, 60_000  # tokens counted and tokens scored, the same for every source
DOMAINS = ("math", "physics", "biology", "chemistry", "earth", "quant")


def paragraphs(body):
    """The text of every <p> element of a page, wherever it sits on the page."""
    found = re.findall(r"(?s)<p>(.*?)</p>", body.decode("utf8", errors="replace"))
    return [html.unescape(re.sub(r"<[^>]+>", "", p)) for p in found]


def cut(items, every=5):
    """(train, test): every fifth item is kept apart for scoring, the rest is for counting."""
    return "\n\n".join(x for i, x in enumerate(items) if i % every), "\n\n".join(items[::every])


truth = load_truth(0, 4000)
web = [r for r in iter_warc(make_mini_crawl()) if truth.get(r.url, {}).get("kind") == "content"]
web = [(r.url.split("/")[2], paragraphs(r.body)) for r in web
       if truth[r.url]["lang"] == "en" and truth[r.url]["domain"] != "code"]
chapters = load_documents("base", "train")
pieces = {"web": ["\n".join(found) for _, found in web]}
for domain in DOMAINS:
    pieces[domain] = [text for d, _, text in chapters if d == domain]
pieces["code"] = load_text("code").split("\n\n\n")
pieces["languages"] = [p for lang in LANGUAGES[1:] for p in load_language(lang).split("\n\n")]
sources = {name: cut(items) for name, items in pieces.items()}
print(f"{'source':<11}{'pieces':>7}{'train chars':>13}{'test chars':>12}  starts")
for name, (train, test) in sources.items():
    print(f"{name:<11}{len(pieces[name]):7d}{len(train):13,d}{len(test):12,d}  {train[:24]!r}")
tok = load_tokenizer()
ids = {name: (tok.encode(train), tok.encode(test)) for name, (train, test) in sources.items()}
print("source      chars/token  distinct  line  digits  symbols")
for name, (train, _) in sources.items():
    words = train.split()[:20_000]
    line = statistics.median(len(x) for x in train.splitlines() if x.strip())
    digits = sum(c.isdigit() for c in train) / len(train)
    symbols = sum(not (c.isalnum() or c.isspace()) for c in train) / len(train)
    print(f"{name:<11}{len(train) / len(ids[name][0]):12.2f}{len(set(words)) / len(words):10.1%}{line:6.0f}"
          f"{digits:8.1%}{symbols:9.1%}")
print(f"{'source':<11}{'nats/token':>11}{'nats/char':>10}")
for name, (train, test) in ids.items():
    loss = backoff_val_loss(train[:N], 3, tok.vocab_size, 10, val=test[:M])
    print(f"{name:<11}{loss:11.3f}{loss * M / len(tok.decode(test[:M])):10.3f}")
names = [name for name in ids if name != "web"]  # the web pages are copies of the chapters: kept out
print("counted on (rows), scored on (columns), nats per token")
print(" " * 10 + "".join(f"{name[:5]:>7}" for name in names))
cross = {}
for a in names:
    for b in names:
        cross[a, b] = backoff_val_loss(ids[a][0][:N], 3, tok.vocab_size, 10, val=ids[b][1][:M])
    print(f"{a:<10}" + "".join(f"{cross[a, b]:7.2f}" for b in names))
print("what each source brings: its own score, and the best any other source does on it")
for b in names:
    other = min((cross[a, b], a) for a in names if a != b)
    print(f"  {b:<10} own {cross[b, b]:.2f}, best other {other[0]:.2f} ({other[1]}), gap {other[0] - cross[b, b]:.2f}")
print("== the web source: paragraphs that recur on three or more pages of one site")
seen = Counter((host, p) for host, found in web for p in set(found))
template = {key for key, n in seen.items() if n >= 3}
kind = {key: "footer" if key[1].startswith("\u00a9") else "newsletter" if "newsletter" in key[1] else "other"
        for key in template}
chars = Counter(kind.get((host, p), "text") for host, found in web for p in found for _ in p)
print(f"  {len(template)} such paragraphs on {len({h for h, _ in template})} sites")
for name in ("footer", "newsletter", "other"):
    share = chars[name] / chars.total()
    print(f"  {name:<11}{sum(k == name for k in kind.values()):4d} paragraphs, {share:5.1%} of the characters")
print(f"  for example: {ascii(min(p for k, p in template if kind[k, p] == 'footer')[:64])}")
kept = cut(["\n".join(p for p in found if (host, p) not in template) for host, found in web])
only = "\n".join(p for i, (host, found) in enumerate(web) if i % 5 == 0 for p in found if (host, p) in template)
for label, (train, test) in (("as read", sources["web"]), ("template dropped", kept), ("template alone", ("", only))):
    score = ids["web"][0][:N] if label == "template alone" else tok.encode(train)[:N]
    print(f"  {label:<17} {backoff_val_loss(score, 3, tok.vocab_size, 10, val=tok.encode(test)[:M]):.3f} nats/token")
