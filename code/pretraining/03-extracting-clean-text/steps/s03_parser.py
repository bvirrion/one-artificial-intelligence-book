import multiprocessing
import textwrap
from html.parser import HTMLParser

from lab.crawl import iter_warc, load_truth, make_mini_crawl

truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl())
           if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
page = records[0].body.decode("utf8")


class Text(HTMLParser):
    """The text of a page outside <script> and <style>, with entities decoded."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def strip_tags(page):
    parser = Text()
    parser.feed(page)
    parser.close()
    return "".join(parser.parts)


def watchdog(function, argument, seconds=5):
    """function(argument) in another process, or None if it has not finished after `seconds`."""
    with multiprocessing.Pool(1) as pool:  # leaving the block terminates the worker
        try:
            return pool.apply_async(function, (argument,)).get(seconds)
        except multiprocessing.TimeoutError:
            return None


text = strip_tags(page)
print(f"{len(page)} characters of HTML, {len(text)} left once the tags are gone:")
for line in textwrap.wrap(text, 92)[:7]:
    print(f"  {line}")
broken = page.replace("starts here -->", "starts here ->")  # one dash lost
broken = broken[: broken.index("<!-- tracking") + 30]  # and the page cut short by the crawler
for name, html in (("clean page", page), ("broken page", broken)):
    out = watchdog(strip_tags, html)
    print(f"{name}: {'still running after 5 s, stopped' if out is None else f'{len(out)} characters left'}")
    print(f"  does it hold the article's second sentence? {'Wien' in (out or '')}")
