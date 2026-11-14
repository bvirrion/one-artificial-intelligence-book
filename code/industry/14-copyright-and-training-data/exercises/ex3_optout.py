"""Exercise 3: an invented site's robots.txt, read by Python's standard parser for three invented
crawlers: which paths each may fetch. The file asks; nothing in it stops a crawler."""
from urllib.robotparser import RobotFileParser

ROBOTS = """\
User-agent: TrainBot
Disallow: /

User-agent: SearchBot
Disallow: /drafts/

User-agent: *
Disallow: /drafts/
Disallow: /archive/
"""
PATHS = ["/", "/articles/one.html", "/archive/2019.html", "/drafts/next.html"]

parser = RobotFileParser()
parser.parse(ROBOTS.splitlines())
print(f"{'path':22}" + "".join(f"{a:>12}" for a in ("TrainBot", "SearchBot", "OtherBot")))
for path in PATHS:
    cells = ["allowed" if parser.can_fetch(a, "https://example.org" + path) else "asked not"
             for a in ("TrainBot", "SearchBot", "OtherBot")]
    print(f"{path:22}" + "".join(f"{c:>12}" for c in cells))
