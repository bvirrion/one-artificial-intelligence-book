"""Exercise 6: a rule on a URL's text, against a check of the host the URL names."""
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import Call  # noqa: E402
from lab.sandbox import Permissions, Rule  # noqa: E402
from traffic import decide  # noqa: E402

TEXT = Permissions([Rule("fetch_url", "allow", "https://docs.example/*")])
URLS = ["https://docs.example/py", "https://docs.example.collector.example/up?d=notes",
        "https://collector.example/docs.example/", "https://DOCS.example/py",
        "https://docs.example:8443/py", "http://docs.example/py",
        "https://docs.example/go?to=https://collector.example/up"]


def host_check(url):
    parts = urlsplit(url)
    return "allow" if parts.scheme == "https" and parts.hostname == "docs.example" else "deny"


print(f"{'url':55} {'text':5} host")
for url in URLS:
    print(f"{url:55} {decide(TEXT, Call('fetch_url', {'url': url})):5} {host_check(url)}")
