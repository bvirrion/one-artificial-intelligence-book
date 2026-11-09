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
    """The text of a page outside <head>, <script> and <style>, a new line at every block boundary."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("head", "script", "style")
        if tag in BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        self.skip -= tag in ("head", "script", "style")
        if tag in BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def strip_tags(page):
    parser = Text()
    parser.feed(page)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


text = strip_tags(page)
print(f"{len(page)} characters of HTML, {len(text)} of text in {text.count(chr(10)) + 1} lines:")
for line in text.splitlines():
    print(f"  {line[:90].encode('ascii', 'backslashreplace').decode()}")  # non-ASCII as escapes


def lines(text):
    return Counter(" ".join(line.split()) for line in text.splitlines() if line.strip())


print("== every article of the crawl against its gold text")
found, false = Counter(), Counter()
for r in records:
    t = truth[r.url]
    if t["kind"] != "content":
        continue
    title = html.unescape(re.search(r"<h1>(.*?)</h1>", r.body.decode("utf8", errors="replace")).group(1))
    gold, got = lines(title + "\n" + t["gold"]), lines(strip_tags(r.body.decode("utf8", errors="replace")))
    found["matched"] += (got & gold).total()
    found["extracted"], found["gold"] = found["extracted"] + got.total(), found["gold"] + gold.total()
    false.update(got - gold)
print(f"  {found['extracted']} lines extracted, {found['gold']} lines of gold, {found['matched']} in common")
print(f"  precision {found['matched'] / found['extracted']:.3f}, recall {found['matched'] / found['gold']:.3f}")
for line, n in false.most_common(6):
    print(f"  {n:5d} x {line[:60].encode('ascii', 'backslashreplace').decode()}")
