"""Derive chapter 17's count tables from the five job boards cached on 2026-11-13. Only counts are
written: postings by firm and role family; postings naming each keyword of data/industry/
keyword_books.csv, by where in the posting; postings naming each book's keywords in their
qualifications; substring against word counts for two short tokens, with the words that contain
them; and the coverage audit's patterns rerun. No posting text, title, name or pay is written.
Run once by hand; the raw files are not committed and CI has no copy."""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs  # noqa: E402

ROOT = jobs.ROOT
OUT = ROOT / "data/industry"
LEDGER = {"Anthropic": "F1", "OpenAI": "F2", "xAI": "F3", "Cohere": "F4", "Scale AI": "F5"}
WHERE = ["any", "qualifications", "required", "preferred", "unmarked"]
TOKENS = {"rl": r"\brl\b", "ml": r"\bml\b"}
TITLES = ["member of technical staff", "research scientist", "researcher", "research engineer",
          "machine learning engineer", "software engineer", "research (scientist|engineer)"]


def keywords():
    rows = list(csv.DictReader((OUT / "keyword_books.csv").open(encoding="utf8")))
    return [(r["keyword"], re.compile(r["pattern"]), [b for b in r["books"].split(";") if b]) for r in rows]


def texts(p):
    t = {k: p["text"][k].lower() for k in ("required", "preferred", "unmarked", "other")}
    t["qualifications"] = " ".join(t[k] for k in ("required", "preferred", "unmarked"))
    t["any"] = " ".join([p["title"].lower(), t["qualifications"], t["other"]])
    return t


def write(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def audit_rerun():
    """The audit's own filter, cleaning and patterns (sources/coverage_tally.py), on today's cache."""
    src = (ROOT / "sources/coverage_tally.py").read_text(encoding="utf8")
    ns = {}
    exec(src[src.index("import html"):src.index("pool = []")].replace("RAW = Path(sys.argv[1])", ""), ns)
    import json
    pool = []
    for name in ["anthropic", "openai", "xai", "cohere", "scaleai"]:
        d = json.loads((jobs.CACHE / f"jobs_{name}_{jobs.DATE}.json").read_text(encoding="utf8"))
        js = [(j.get("title", ""), [s.strip() for s in re.split(r"(?<=[.!?;:])\s+", ns["clean"](
            j.get("content") or j.get("descriptionHtml") or "")) if s.strip()]) for j in d["jobs"]]
        df = Counter()
        for _, ss in js:
            df.update(set(ss))
        cut = max(4, 0.03 * len(js))
        pool += [(t, " ".join(s for s in ss if df[s] < cut)) for t, ss in js
                 if ns["INCLUDE"].search(t) and not ns["EXCLUDE"].search(t)]
    c = Counter()
    for t, b in pool:
        txt = (t + " " + b).lower()
        for k, rx in ns["STRICT"].items():
            c[k] += bool(re.search(rx, txt))
    return len(pool), c


def audit_table():
    """The audit's printed counts of 2026-11-05, read from its own file."""
    text = (ROOT / "sources/COVERAGE_AUDIT.md").read_text(encoding="utf8")
    block = text[text.index("## Job-scan results"):text.index("## What the audit changed")]
    out = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[1].isdigit():
            out[cells[0]] = int(cells[1])
            if cells[5].isdigit():
                out[cells[4]] = int(cells[5])
    return out


SAME = {"post-training / fine-tuning": "post-training / finetuning",
        "human / synthetic data": "human data / synthetic data"}


def main():
    posts = jobs.load_all()
    kws = keywords()
    fam = Counter((p["firm"], p["family"]) for p in posts)
    has = Counter((p["firm"], p["family"], k) for p in posts
                  for k in ("qualifications", "required", "preferred", "unmarked") if texts(p)[k].strip())
    write("jobs_families.csv", ["firm", "family", "postings", "with_qualifications", "with_required",
                                "with_preferred", "with_unmarked", "ledger"],
          [[f, x, fam[f, x]] + [has[f, x, k] for k in ("qualifications", "required", "preferred", "unmarked")]
           + [LEDGER[f]] for f in LEDGER for x in jobs.FAMILY_ORDER if fam[f, x]])
    tc = Counter((p["firm"], t) for p in posts for t in TITLES if re.search(t, p["title"].lower()))
    write("jobs_titles.csv", ["firm", "title_words", "postings", "ledger"],
          [[f, t, tc[f, t], LEDGER[f]] for f in LEDGER for t in TITLES])
    kc, bc, sc, words = Counter(), Counter(), Counter(), defaultdict(Counter)
    for p in posts:
        t = texts(p)
        key = (p["firm"], p["family"])
        for k, rx, _books in kws:
            for w in WHERE:
                if rx.search(t[w]):
                    kc[key + (k, w)] += 1
        for b in sorted({b for k, rx, books in kws for b in books if rx.search(t["qualifications"])}, key=int):
            bc[key + (b,)] += 1
        for tok, rx in TOKENS.items():
            sc[key + (tok, "substring")] += tok in t["any"]
            sc[key + (tok, "word")] += bool(re.search(rx, t["any"]))
            for wd in set(re.findall(r"[a-z0-9]*" + tok + r"[a-z0-9]*", t["any"])):
                if wd != tok:
                    words[tok][wd] += 1
    write("jobs_keywords.csv", ["firm", "family", "keyword", "where", "postings", "ledger"],
          [[f, x, k, w, kc[f, x, k, w], LEDGER[f]] for f in LEDGER for x in jobs.FAMILY_ORDER
           for k, _, _ in kws for w in WHERE if kc[f, x, k, w]])
    write("jobs_books.csv", ["firm", "family", "book", "postings", "ledger"],
          [[f, x, b, n, LEDGER[f]] for (f, x, b), n in sorted(bc.items(), key=lambda kv: (
              list(LEDGER).index(kv[0][0]), jobs.FAMILY_ORDER.index(kv[0][1]), int(kv[0][2])))])
    write("jobs_substring.csv", ["firm", "family", "token", "rule", "postings", "ledger"],
          [[f, x, tok, r, sc[f, x, tok, r], LEDGER[f]] for f in LEDGER for x in jobs.FAMILY_ORDER
           if fam[f, x] for tok in TOKENS for r in ("substring", "word")])
    write("jobs_token_words.csv", ["token", "word", "postings", "ledger"],
          [[tok, wd, n, "F1;F2;F3;F4;F5"] for tok in TOKENS for wd, n in words[tok].most_common(8)])
    n, c = audit_rerun()
    then = audit_table()
    rows = [["core postings", 208, n]]
    for topic, was in then.items():
        k = SAME.get(topic, topic)
        if k in c:
            rows.append([topic, was, c[k]])
    write("jobs_audit.csv", ["topic", "audit_2026_11_05", "rerun_2026_11_13", "ledger"],
          [r + ["F1;F2;F3;F4;F5"] for r in rows])
    print(f"{len(posts)} postings; families, keywords, books, substrings, words and audit written")


if __name__ == "__main__":
    main()
