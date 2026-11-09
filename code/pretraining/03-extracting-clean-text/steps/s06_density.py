import html
import re
from collections import Counter
from html.parser import HTMLParser

from lab.crawl import iter_warc, load_truth, make_mini_crawl

BLOCKS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "nav", "main", "article", "aside", "footer", "header",
          "section", "form", "pre", "table", "tr", "td", "br"}
truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl())
           if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
page = records[0].body.decode("utf8")


class Text(HTMLParser):
    """The blocks of a page outside <head>, <script> and <style>, each with its characters inside links."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self.parts, self.links, self.skip, self.anchor = [], [], 0, 0, 0

    def flush(self):
        text = "".join(self.parts)
        if text.strip():
            self.blocks.append((text, self.links))
        self.parts, self.links = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("head", "script", "style")
        self.anchor += tag == "a"
        if tag in BLOCKS:
            self.flush()

    def handle_endtag(self, tag):
        self.skip -= tag in ("head", "script", "style")
        self.anchor -= tag == "a"
        if tag in BLOCKS:
            self.flush()

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)
            self.links += len(data.strip()) if self.anchor else 0


def strip_tags(page, max_link_density=1.0):
    """The lines of the blocks whose share of characters inside links is at most max_link_density."""
    parser = Text()
    parser.feed(page)
    parser.close()
    parser.flush()
    kept = [text for text, links in parser.blocks if links / len(text.strip()) <= max_link_density]
    lines = (" ".join(line.split()) for text in kept for line in text.splitlines())
    return "\n".join(line for line in lines if line)


text = strip_tags(page)
print(f"{len(page)} characters of HTML, {len(text)} of text in {text.count(chr(10)) + 1} lines:")
for line in text.splitlines():
    print(f"  {line[:90].encode('ascii', 'backslashreplace').decode()}")  # non-ASCII as escapes


def lines(text):
    return Counter(" ".join(line.split()) for line in text.splitlines() if line.strip())


def score(max_link_density):
    """Precision and recall of lines over every article, and recall on the lines of reference lists."""
    found = Counter()
    for r in records:
        t = truth[r.url]
        if t["kind"] != "content":
            continue
        page = r.body.decode("utf8", errors="replace")
        title = html.unescape(re.search(r"<h1>(.*?)</h1>", page).group(1))
        gold, got = lines(title + "\n" + t["gold"]), lines(strip_tags(page, max_link_density))
        found["matched"] += (got & gold).total()
        found["extracted"], found["gold"] = found["extracted"] + got.total(), found["gold"] + gold.total()
        if t.get("references"):
            refs = lines(t["gold"].split("Further reading")[1])
            found["refs"], found["refs kept"] = found["refs"] + refs.total(), found["refs kept"] + (got & refs).total()
    return found["matched"] / found["extracted"], found["matched"] / found["gold"], found["refs kept"] / found["refs"]


print("== every article of the crawl against its gold text, for seven thresholds of link density")
for threshold in (1.0, 0.9, 0.5, 0.2, 0.1, 0.05, 0.02):
    precision, recall, refs = score(threshold)
    print(f"  at most {threshold:.2f}: precision {precision:.3f}  recall {recall:.3f}  reference lists kept {refs:.3f}")
