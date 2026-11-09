"""Exercise 8: exact copies on mirror sites, their recorded licence and signals against their original's."""
import contextlib
import io
from collections import Counter

from _step import run

with contextlib.redirect_stdout(io.StringIO()):
    ns = run("s14_manifest.py")
truth, licence = ns["truth"], ns["licence"]
record = {m["origin"]: m for m in ns["manifest"] if m["source"] == "web"}
copies = [url for url, t in truth.items() if t.get("dup_kind") == "exact" and t["site_kind"] == "mirror"]
print(f"{len(copies)} exact copies on mirror sites")
count = Counter()
for url in copies:
    original = truth[url]["dup_of"]
    mine, theirs = record[url], record[original]
    count["licence as the original's"] += mine["licence"] == licence(original)
    count["mirror site's own licence differs"] += truth[url]["licence"] != licence(original)
    count["robots: copy no, original yes"] += (not mine["robots"]) and theirs["robots"]
    count["robots: copy yes, original no"] += mine["robots"] and not theirs["robots"]
    count["tdm tag: original reserves"] += theirs["tdm"]
    count["tdm tag: mirror site reserves"] += truth[url]["tdm_reserved"]
for name, n in count.items():
    print(f"  {name:<36}{n:4d}")
