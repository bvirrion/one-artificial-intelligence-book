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
