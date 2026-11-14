"""Read the series' project chapters from the outline (outline/*.md, our own text) into
data/industry/series_projects.csv: book, chapter, title, planned pages, whether the reference run
needs a rented GPU, and the outline's one-line description. Run by hand when the outline changes;
the table is a snapshot, dated in the chapter."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/industry"
BOOK = re.compile(r"^## One Artificial Intelligence Book (\d+) — (.+?) \(")
PROJECT = re.compile(r"^(\d+)\. \*\*Project: ([^*]+)\*\* \((\d+) pp[^)]*\) — (.+)$")


def main():
    rows = []
    for path in sorted((ROOT / "outline").glob("*.md")):
        book = name = None
        for line in path.read_text(encoding="utf8").splitlines():
            if m := BOOK.match(line):
                book, name = int(m.group(1)), m.group(2)
            elif (m := PROJECT.match(line)) and book:
                desc = m.group(4).strip()
                rows.append([book, name, int(m.group(1)), m.group(2).strip(), int(m.group(3)),
                             int("GPU tier" in desc), desc.replace(" GPU tier.", ""), "own"])
    rows.sort(key=lambda r: (r[0], r[2]))
    with (OUT / "series_projects.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["book", "book_title", "chapter", "title", "pages", "gpu_tier", "description", "ledger"])
        w.writerows(rows)
    print(f"{len(rows)} projects in {len({r[0] for r in rows})} books")


if __name__ == "__main__":
    main()
