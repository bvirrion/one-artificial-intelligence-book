#!/usr/bin/env python3
"""Download a public dataset, once, and check it. Nothing downloaded is committed.

    tools/fetch_data.py <slug>                 every dataset of a book
    tools/fetch_data.py <slug> <name>          one of them
    tools/fetch_data.py <slug> <name> --pin    print the checksum of a first download, to paste into the list

data/<slug>/SOURCES.json lists a book's datasets:

    [{"name": "wine.csv", "url": "https://...", "sha256": "...", "licence": "CC BY 4.0", "page": "https://..."}]

Files land in .data-cache/<slug>/<name> (gitignored). Each one also needs a line in data/<slug>/LICENSES.md, and small
derived tables may be committed in data/<slug>/. Tests that need a download are `reference` tests: CI has no network.
No source that asks for an e-mail address is used, and the user agent below is the only identity sent.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "one-ai-book-fetch/1.0"


def path(slug: str, name: str) -> Path:
    """Where a dataset lands."""
    return ROOT / ".data-cache" / slug / name


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(slug: str, entry: dict, pin: bool) -> bool:
    target = path(slug, entry["name"])
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(entry["url"], headers={"User-Agent": USER_AGENT})
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        partial.rename(target)
    got = sha256(target)
    if pin:
        print(f"{entry['name']}: sha256 {got}")
        return True
    if got != entry.get("sha256"):
        print(f"CHECKSUM {entry['name']}: got {got}, the list says {entry.get('sha256')}")
        return False
    print(f"ok {entry['name']}")
    return True


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    slug = args[0]
    entries = json.loads((ROOT / "data" / slug / "SOURCES.json").read_text(encoding="utf8"))
    wanted = [e for e in entries if len(args) < 2 or e["name"] == args[1]]
    if not wanted:
        print(f"no dataset {args[1]} in data/{slug}/SOURCES.json")
        return 1
    return 0 if all([fetch(slug, e, "--pin" in sys.argv) for e in wanted]) else 1


if __name__ == "__main__":
    sys.exit(main())
