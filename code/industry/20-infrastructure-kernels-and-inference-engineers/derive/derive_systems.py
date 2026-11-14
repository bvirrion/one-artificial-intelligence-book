"""Derive chapter 20's count tables from the job boards cached on 2026-11-13, for the postings of
chapter 17's infrastructure-and-systems family: each posting's sub-family by title; each
qualification sentence's books through chapter 17's keyword table, then through that table and
the synonym table data/industry/systems_synonyms.csv (ours, typed from the outline); which
synonyms do the work; and the languages and tools named anywhere in a posting's text. Counts
only: no posting text, title, name or pay. Run once by hand; the raw files are not committed
and CI has none."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/17-the-map-of-roles/derive"))
import jobs  # noqa: E402

OUT = ROOT / "data/industry"
LEDGER = {"Anthropic": "F1", "OpenAI": "F2", "xAI": "F3", "Cohere": "F4", "Scale AI": "F5"}
SUB = {  # a sub-family by title; first match wins
    "security": r"security",
    "IT": r"\bit systems|\bit\b",
    "data centres and hardware": r"data ?cent|hardware|firmware|\brtl\b|asic|power|battery|energy|rack|structural|"
                                 r"controls|substation|optics|community|land and|commissioning|workforce|asset|"
                                 r"supply|sourcing|capacity delivery|memphis|industrial|planning|planner|deals",
    "networking": r"network",
    "kernels, compilers and performance": r"kernels?/cuda|kernel performance|\bcuda\b|compiler|\btpu\b|performance|"
                                          r"silicon|accelerator",
    "inference and serving": r"inference|serving",
    "infrastructure and platforms": r"infrastructure|infra\b|platform|cluster|distributed|storage|compute|fleet|\bgpu|"
                                    r"\bhpc\b|supercomput|reliability|\bsre\b|observability|ci/cd|operating systems?|"
                                    r"linux|systems",
}
GO = r"\bgolang\b|\bgo\b(?=,| or |\)|\.)|(?<=, )go\b(?! deep)(?![/-])|(?<=or )go\b(?! deep)(?![/-])"
TOOLS = {"Python": r"\bpython\b", "C++": r"c\+\+", "Rust": r"\brust\b", "Go": GO,
         "Java or Scala": r"\bjava\b|\bscala\b", "TypeScript": r"typescript|javascript",
         "CUDA": r"\bcuda\b", "Triton": r"\btriton\b", "PyTorch": r"pytorch", "JAX": r"\bjax\b",
         "Kubernetes": r"kubernetes|\bk8s\b", "Terraform": r"terraform", "Linux": r"\blinux\b",
         "cloud": r"\baws\b|\bgcp\b|\bazure\b|cloud"}
ORDER = list(SUB) + ["other"]


def sub_family(title):
    t = title.lower()
    return next((k for k, rx in SUB.items() if re.search(rx, t)), "other")


def table(name):
    return list(csv.DictReader((OUT / name).open(encoding="utf8")))


def write(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    posts = [p for p in jobs.load_all() if p["family"] == "infrastructure and systems"]
    kws = [(re.compile(r["pattern"]), [b for b in r["books"].split(";") if b]) for r in table("keyword_books.csv")]
    syn = [(r["term"], re.compile(r["pattern"]), r["book"]) for r in table("systems_synonyms.csv")]
    fam, lines, books, rescue, tools, size = (Counter() for _ in range(6))
    for p in posts:
        s = sub_family(p["title"])
        fam[p["firm"], s] += 1
        size[s] += 1
        q = " ".join(p["text"][k] for k in ("required", "preferred", "unmarked")).lower()
        anywhere = " ".join(p["text"].values()).lower()
        for name, rx in TOOLS.items():
            tools[s, name] += bool(re.search(rx, anywhere))
        for sent in jobs.sentences(q):
            if re.search(r"\$\s?\d|\busd\b", sent):
                continue
            a = {b for rx, bs in kws if rx.search(sent) for b in bs}
            hits = [(t, b) for t, rx, b in syn if rx.search(sent)]
            c = a | {b for _, b in hits}
            lines[s, "sentences"] += 1
            lines[s, "keyword table"] += bool(a)
            lines[s, "with synonyms"] += bool(c)
            lines[s, "without 'performance'"] += bool(a | {b for t, b in hits if t != "performance"})
            for b in a:
                books[s, "keyword table", b] += 1
            for b in c:
                books[s, "with synonyms", b] += 1
            if not a:
                for t in dict.fromkeys(t for t, _ in hits):
                    rescue[s, t] += 1
    write("jobs_systems.csv", ["firm", "subfamily", "postings", "ledger"],
          [[f, s, fam[f, s], LEDGER[f]] for f in LEDGER for s in ORDER if fam[f, s]])
    write("jobs_systems_lines.csv", ["subfamily", "measure", "sentences", "ledger"],
          [[s, m, lines[s, m], "F1;F2;F3;F4;F5"] for s in ORDER if size[s]
           for m in ("sentences", "keyword table", "with synonyms", "without 'performance'")])
    write("jobs_systems_books.csv", ["subfamily", "rule", "book", "sentences", "ledger"],
          [[s, r, b, books[s, r, b], "F1;F2;F3;F4;F5"] for s in ORDER for r in ("keyword table", "with synonyms")
           for b in sorted({b for (u, v, b) in books if u == s and v == r}, key=int)])
    write("jobs_systems_rescue.csv", ["subfamily", "synonym", "sentences", "ledger"],
          [[s, t, rescue[s, t], "F1;F2;F3;F4;F5"] for s in ORDER for t, _, _ in syn if rescue[s, t]])
    write("jobs_systems_tools.csv", ["subfamily", "tool", "postings", "subfamily_postings", "ledger"],
          [[s, t, tools[s, t], size[s], "F1;F2;F3;F4;F5"] for s in ORDER if size[s] for t in TOOLS])
    print(f"{len(posts)} systems postings: sub-families, coverage, synonyms and tools written")


if __name__ == "__main__":
    main()
