"""Build math_links.csv: which chapter of One Math Book uses a term that another chapter defines.

Run by hand from a checkout with ../one-math-book beside this repository. Nothing is downloaded.
A row "from,to" means that chapter `from` links to a definition in chapter `to`. Solutions are left out.
"""
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = HERE.parents[2] / "one-math-book" / "parts"


def slug(path):
    book = path.parent.name.replace("bachelor-", "u").replace("grade-", "g")
    return f"{book}/{path.stem}"


files = sorted(p for p in PARTS.glob("*/*.tex"))
label_home = {}
for path in files:
    for label in re.findall(r"\\label\{((?:def|thm|lem|prop|cor)[^}]*)\}", path.read_text(encoding="utf8")):
        label_home[label] = path
edges = defaultdict(set)
for path in files:
    for label in re.findall(r"\\omterm\{([^}]*)\}", path.read_text(encoding="utf8")):
        home = label_home.get(label)
        if home is not None and home != path:
            edges[slug(path)].add(slug(home))
rows = sorted((a, b) for a, targets in edges.items() for b in targets)
(HERE / "math_links.csv").write_text("from,to\n" + "".join(f"{a},{b}\n" for a, b in rows), encoding="utf8")
print(len(rows), "links among", len({x for row in rows for x in row}), "chapters")
