"""Derive chapter 23's count table from the job boards cached on 2026-11-13: how each posting states
equity, if at all. On the Ashby boards (OpenAI, Cohere) a tier of the posted pay can carry an equity
component; on the Greenhouse boards (Anthropic, xAI, Scale AI) only the text can say it. A posting
counts once, by the first way that applies: a flag in the posted pay, a sentence in the text, or not
stated; and separately if any equity amount is stated. Counts only: no posting text, title, name or
individual's pay. Run once by hand; the raw files are not committed and CI has none."""
import csv
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / ".data-cache/industry"
OUT = ROOT / "data/industry"
DATE = "2026-11-13"
FIRMS = {"anthropic": ("Anthropic", "F8"), "openai": ("OpenAI", "F9"), "xai": ("xAI", "F10"),
         "cohere": ("Cohere", "F11"), "scaleai": ("Scale AI", "F12")}
WAYS = ["a flag in the posted pay", "a sentence in the text", "not stated"]
SENTENCE = re.compile(r"includes? (base salary, )?equity|granted equity|equity grant|equity participation|"
                      r"base \+ equity", re.I)          # role equity, not "equity donation matching"


def text(raw):
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(raw or ""))).split())


def way(j):
    comps = [c for t in (j.get("compensation") or {}).get("compensationTiers") or []
             for c in t.get("components") or [] if str(c.get("compensationType", "")).startswith("Equity")]
    amount = any(c.get("minValue") is not None or c.get("maxValue") is not None for c in comps)
    if comps:
        return WAYS[0], amount
    body = text(j.get("content") or j.get("descriptionHtml"))
    return (WAYS[1] if SENTENCE.search(body) else WAYS[2]), amount


def main():
    rows = []
    for key, (firm, ledger) in FIRMS.items():
        d = json.loads((CACHE / f"jobs_{key}_{DATE}.json").read_text(encoding="utf8"))
        jobs = [j for j in d["jobs"] if j.get("isListed", True)]
        n, amounts = Counter(), Counter()
        for j in jobs:
            w, a = way(j)
            n[w] += 1
            amounts[w] += a
        rows += [[firm, w, n[w], amounts[w], ledger] for w in WAYS]
    with (OUT / "jobs_equity.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["firm", "how", "postings", "amount_stated", "ledger"])
        w.writerows(rows)
    print(f"{sum(r[2] for r in rows)} postings written")


if __name__ == "__main__":
    main()
