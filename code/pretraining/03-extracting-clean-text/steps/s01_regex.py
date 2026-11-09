import re
import textwrap

from lab.crawl import iter_warc, load_truth, make_mini_crawl

truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl())
           if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
page = records[0].body.decode("utf8")


def strip_tags(page):
    """Delete everything between < and >."""
    return re.sub(r"<[^>]+>", "", page)


text = strip_tags(page)
print(f"{len(page)} characters of HTML, {len(text)} left once the tags are gone:")
for line in textwrap.wrap(text, 92)[:7]:
    print(f"  {line}")
