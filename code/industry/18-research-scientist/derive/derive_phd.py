"""Derive data/industry/jobs_phd.csv and jobs_evidence.csv from the job boards cached on
2026-11-13: for every posting of the two research families, how its text treats a doctorate.
Each line naming one is typed by the rules below: preferred (a preferred list, or the word);
or equivalent (a master's, another degree or experience accepted instead); required (a
required list); unmarked (any other list). A line about a doctorate held or planned is not a
request. A posting takes the strongest of its lines. jobs_evidence.csv counts the postings
whose qualifications ask for each kind of evidence, and Anthropic's firm-wide
minimum-education line. Counts only. Run once by hand; the raw files are not committed and CI
has no copy."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/17-the-map-of-roles/derive"))
import jobs  # noqa: E402

PHD = re.compile(r"\bph\.?\s?d\b|doctora", re.I)
ALTERNATIVE = re.compile(r"\bor\b[^.;]*\b(equivalent|experience|other degree)|master|\bms\b", re.I)
FUTURE = re.compile(r"pursu|beyond the ph|considering", re.I)
FAMILIES = ["research scientist", "research engineer"]
EVIDENCE = {  # kinds of evidence a qualification line can ask for
    "publications": r"publication|publish|first[- ]author|\bpapers?\b",
    "named venues": r"\bneurips\b|\bicml\b|\biclr\b|\bacl\b|\bemnlp\b|\bcvpr\b",
    "research record": r"track record|research (record|experience)|record of",
    "open source": r"open[- ]source|github",
    "years of experience": r"\d+\+? years",
    "a degree": r"\bdegree\b|\bbachelor|\bmaster|\bph\.?\s?d\b|\bms\b|\bbs\b",
}
ORDER = ["required", "or equivalent", "unmarked", "preferred", "none"]
LEDGER = {"Anthropic": "F1", "OpenAI": "F2", "xAI": "F3", "Cohere": "F4", "Scale AI": "F5"}


def line_kind(heading, line):
    if FUTURE.search(line):
        return None                                 # a doctorate mentioned, not asked for
    k = jobs.kind(heading)
    if "preferred" in line.lower() or k == "preferred":
        return "preferred"
    if ALTERNATIVE.search(line):
        return "or equivalent"
    return "required" if k == "required" else "unmarked"


def classify(p):
    kinds = {line_kind(h, line) for h, line in p["sections"] if PHD.search(line)} - {None}
    return next((k for k in ORDER if k in kinds), "none")


def main():
    posts = [p for p in jobs.load_all() if p["family"] in FAMILIES]
    cat = Counter((p["firm"], p["family"], classify(p)) for p in posts)
    naive = Counter((p["firm"], p["family"]) for p in posts
                    if any(PHD.search(line) for _, line in p["sections"]))
    with (ROOT / "data/industry/jobs_phd.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["firm", "family", "category", "postings", "ledger"])
        for firm in LEDGER:
            for fam in FAMILIES:
                for k in ORDER + ["names a doctorate"]:
                    n = naive[firm, fam] if k == "names a doctorate" else cat[firm, fam, k]
                    if n:
                        w.writerow([firm, fam, k, n, LEDGER[firm]])
    sys.path.insert(0, str(ROOT / "code/industry/17-the-map-of-roles/derive"))
    from derive_jobs import texts
    ev = Counter((p["firm"], p["family"], k) for p in posts for k, rx in EVIDENCE.items()
                 if re.search(rx, texts(p)["qualifications"]))
    edu = Counter((p["firm"], p["family"]) for p in posts for _, line in p["sections"]
                  if line.startswith("Minimum education: Bachelor"))
    with (ROOT / "data/industry/jobs_evidence.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["firm", "family", "evidence", "postings", "ledger"])
        for firm in LEDGER:
            for fam in FAMILIES:
                for k in list(EVIDENCE) + ["minimum education: bachelor's or equivalent"]:
                    n = edu[firm, fam] if k.startswith("minimum") else ev[firm, fam, k]
                    w.writerow([firm, fam, k, n, LEDGER[firm]])
    print(f"{len(posts)} research postings typed")


if __name__ == "__main__":
    main()
