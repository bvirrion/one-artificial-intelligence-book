import multiprocessing
import re
import textwrap

from lab.crawl import iter_warc, load_truth, make_mini_crawl

truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl())
           if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
page = records[0].body.decode("utf8")


def strip_tags(page):
    """Delete comments, then everything between < and >."""
    page = re.sub(r"<!--(.|\s)*?-->", "", page)
    return re.sub(r"<[^>]+>", "", page)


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
