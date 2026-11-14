"""Derive chapter 21's count tables from the job boards cached on 2026-11-13: the applied family's
postings by sub-family (by title); requirement profiles of the applied sub-families against the
research families; the duties of forward-deployed postings by activity; qualification sentences
against the books, through chapter 17's keyword table and the applied synonym table
data/industry/applied_synonyms.csv (ours, typed from the outline); and the posted base-salary
ranges, as counts of postings in $10,000 bands of the range's midpoint, by firm, family and the
place the range applies to. Counts only: no posting text, title, name or individual's pay. Run once
by hand; the raw files are not committed and CI has none."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/17-the-map-of-roles/derive"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jobs  # noqa: E402
import pay  # noqa: E402

OUT = ROOT / "data/industry"
LEDGER = {"Anthropic": "F1", "OpenAI": "F2", "xAI": "F3", "Cohere": "F4", "Scale AI": "F5"}
ALL = "F1;F2;F3;F4;F5"
SUB = {  # applied sub-family by title; first match wins
    "data science": r"data scien",
    "forward deployed": r"forward deployed|\(fde\)",
    "applied AI engineer": r"applied ai (engineer|demo)|frontier agents engineer|full-stack|software engineer|"
                           r"deployment engineer|tech lead",
    "architects and solutions": r"architect|solutions",
    "deployment and customer success": r"deployment|customer success|delivery|activation|strategist|manager|lead",
}
SUB_ORDER = list(SUB) + ["other applied"]
RESEARCH = ("research scientist", "research engineer")
GROUPS = SUB_ORDER[:-1] + ["research", "software engineering"]
CATS = {  # a requirement category, matched in a posting's qualification text
    "customers": r"customer|client|stakeholder|enterprise",
    "communication": r"communicat|present|written|writing|explain|storytell",
    "travel": r"travel",
    "code": r"python|javascript|typescript|\bsql\b|\bcode\b|coding|programming|software engineering|full[- ]stack",
    "LLM applications": r"\bllms?\b|large language model|prompt|\brag\b|retrieval|agent|fine-tun|generative ai|genai",
    "research": r"research|publication|ph\.?d|novel|state-of-the-art",
    "evaluation": r"\bevals?\b|evaluations?\b|benchmark",
    "experiments and statistics": r"a/b|experiment|statistic|causal|regression|hypothes",
    "product": r"\bproduct",
    "years stated": r"\d+\+? years",
}
DUTY_HEAD = re.compile(r"you.ll|you will|responsibilit|in this role|the role|day to day|what you.?ll do|"
                       r"you.?ll be|your impact|what you will", re.I)
ACTIVITIES = {  # a duty sentence's activities; a sentence can have several
    "customers": r"customer|client|stakeholder|executive|partner|user",
    "building": r"\bbuild|\bship|prototyp|develop|implement|\bwrit|\bcode|integrat|deploy|architect|design",
    "evaluation": r"\bevals?\b|evaluations?\b|measur|benchmark|\btest|metric",
    "feedback to product and research": r"feedback|product team|research team|roadmap|insight",
    "travel": r"travel|on-?site",
}
PLACES = ["California, New York or Washington", "elsewhere in the US", "abroad"]
BAND = 10_000                                        # dollars (or the posting's currency) per band
TIER_NAMES = [("Canada", r"canada|toronto|montreal|ottawa"), ("zone A", r"zone a"), ("zone B", r"zone b"),
              ("all other US states", r"other|elsewhere"), ("remote US", r"remote"),
              ("Washington DC and other states", r"washington ?,? ?dc|hawaii|texas|colorado"),
              ("St. Louis", r"st\. louis"), ("same tier", r".")]


def sub_family(title):
    for name, rx in SUB.items():
        if re.search(rx, title, re.I):
            return name
    return "other applied"


def group(p):
    if p["family"] == "applied AI and data science":
        return sub_family(p["title"])
    if p["family"] in RESEARCH:
        return "research"
    return p["family"] if p["family"] == "software engineering" else None


def qual(p):
    return " ".join(p["text"][k] for k in ("required", "preferred", "unmarked"))


def table(name):
    return list(csv.DictReader((OUT / name).open(encoding="utf8")))


def write(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def tier_name(label, tier):
    if tier == "SF, NY, Seattle":
        return "same tier"
    return next(n for n, rx in TIER_NAMES if re.search(rx, label or "other", re.I))


def main():
    posts = jobs.load_all()
    kws = [(re.compile(r["pattern"]), [b for b in r["books"].split(";") if b]) for r in table("keyword_books.csv")]
    syn = [(r["term"], re.compile(r["pattern"]), r["book"]) for r in table("applied_synonyms.csv")]
    subs, size, prof, duties, lines, books, rescue = (Counter() for _ in range(7))
    for p in posts:
        g = group(p)
        if p["family"] == "applied AI and data science":
            subs[p["firm"], g] += 1
        if re.search(r"product manager", p["title"], re.I):
            subs[p["firm"], "product managers (any family)"] += 1
        if g is None:
            continue
        size[g] += 1
        q = qual(p).lower()
        for c, rx in CATS.items():
            prof[g, c] += bool(re.search(rx, q))
        if g == "forward deployed":
            for head, line in p["sections"]:
                if DUTY_HEAD.search(head) and jobs.kind(head) not in ("required", "preferred"):
                    for s in jobs.sentences(line):
                        acts = [a for a, rx in ACTIVITIES.items() if re.search(rx, s, re.I)]
                        duties[p["firm"], ";".join(acts) or "none"] += 1
        if g in RESEARCH or g in ("research", "software engineering"):
            continue
        for sent in jobs.sentences(qual(p)):
            if re.search(r"\$\s?\d|\busd\b", sent, re.I):
                continue
            s = sent.lower()
            a = {b for rx, bs in kws if rx.search(s) for b in bs}
            hits = [(t, b) for t, rx, b in syn if rx.search(s)]
            c = a | {b for _, b in hits}
            lines[g, "sentences"] += 1
            lines[g, "keyword table"] += bool(a)
            lines[g, "with synonyms"] += bool(c)
            for b in a:
                books[g, "keyword table", b] += 1
            for b in c:
                books[g, "with synonyms", b] += 1
            if not a:
                for t in dict.fromkeys(t for t, _ in hits):
                    rescue[g, t] += 1
    bands, tiers, shape, places = Counter(), Counter(), Counter(), Counter()
    for p in pay.ranges():
        shape[p["firm"], min(len(p["ranges"]), 4)] += 1
        places[p["firm"], p["place"], bool(p["ranges"])] += 1
        if not p["ranges"]:
            continue
        r = p["ranges"][0]
        mid = (r["lo"] + r["hi"]) / 2
        bands[p["firm"], p["family"], "first stated", r["tier"], r["currency"], int(mid // BAND) * BAND // 1000] += 1
        top = [x for x in p["ranges"] if x["tier"] == "SF, NY, Seattle"]
        if not top:
            continue
        m0 = (top[0]["lo"] + top[0]["hi"]) / 2
        bands[p["firm"], p["family"], "SF, NY, Seattle", "SF, NY, Seattle", "USD", int(m0 // BAND) * BAND // 1000] += 1
        for x in p["ranges"]:
            if x is top[0]:
                continue
            ratio = (x["lo"] + x["hi"]) / 2 / m0
            tiers[p["firm"], tier_name(x["label"] or x["place"], x["tier"]), x["currency"],
                  f"{int(ratio * 100 + 1e-9) / 100:.2f}"] += 1
    write("jobs_applied.csv", ["firm", "subfamily", "postings", "ledger"],
          [[f, s, subs[f, s], LEDGER[f]] for f in LEDGER for s in SUB_ORDER + ["product managers (any family)"]
           if subs[f, s]])
    write("jobs_applied_profiles.csv", ["group", "category", "postings", "group_postings", "ledger"],
          [[g, c, prof[g, c], size[g], ALL] for g in GROUPS for c in CATS])
    write("jobs_fde_duties.csv", ["firm", "activities", "sentences", "ledger"],
          [[f, a, k, LEDGER[f]] for (f, a), k in sorted(duties.items(), key=lambda kv: (list(LEDGER).index(kv[0][0]),
                                                                                       kv[0][1]))])
    write("jobs_applied_lines.csv", ["subfamily", "measure", "sentences", "ledger"],
          [[s, m, lines[s, m], ALL] for s in SUB_ORDER if lines[s, "sentences"]
           for m in ("sentences", "keyword table", "with synonyms")])
    write("jobs_applied_books.csv", ["subfamily", "rule", "book", "sentences", "ledger"],
          [[s, r, b, books[s, r, b], ALL] for s in SUB_ORDER for r in ("keyword table", "with synonyms")
           for b in sorted({b for (u, v, b) in books if u == s and v == r}, key=int)])
    write("jobs_applied_rescue.csv", ["subfamily", "synonym", "sentences", "ledger"],
          [[s, t, rescue[s, t], ALL] for s in SUB_ORDER for t, _, _ in syn if rescue[s, t]])
    write("jobs_pay_bands.csv", ["firm", "family", "rule", "tier", "currency", "band_k", "postings", "ledger"],
          [[*k, n, LEDGER[k[0]]] for k, n in sorted(bands.items(), key=lambda kv: (
              list(LEDGER).index(kv[0][0]), jobs.FAMILY_ORDER.index(kv[0][1]), kv[0][2], kv[0][3], kv[0][4],
              kv[0][5]))])
    write("jobs_pay_tiers.csv", ["firm", "tier", "currency", "ratio_band", "ranges", "ledger"],
          [[*k, n, LEDGER[k[0]]] for k, n in sorted(tiers.items(), key=lambda kv: (list(LEDGER).index(kv[0][0]),
                                                                                    kv[0][1:]))])
    write("jobs_pay_structure.csv", ["firm", "ranges_stated", "postings", "ledger"],
          [[f, n, shape[f, n], LEDGER[f]] for f in LEDGER for n in range(5)])
    write("jobs_pay_places.csv", ["firm", "place", "range_stated", "postings", "ledger"],
          [[f, pl, r, places[f, pl, r == "yes"], LEDGER[f]] for f in LEDGER for pl in PLACES for r in ("yes", "no")
           if places[f, pl, r == "yes"]])
    print(f"{sum(size.values())} postings in the compared groups; applied, profiles, duties, coverage and pay written")


if __name__ == "__main__":
    main()
