"""Derive chapter 19's count tables from the job boards cached on 2026-11-13, for the postings of
the two research families: the team a title names; the team the text names most (title left
out), and by how much; the board's own department; then, for each team (the title's if it
names one, else the text's), the keywords its qualifications name, each qualification
sentence's books through data/industry/keyword_books.csv, what the sentences no book covers
ask for, the level a title names, the fewest years of experience the qualifications ask,
and the verbs of the duties. Counts only: no posting text, title, name or pay. Run once by
hand; the raw files are not committed and CI has none."""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/17-the-map-of-roles/derive"))
import jobs  # noqa: E402

OUT = ROOT / "data/industry"
LEDGER = {"Anthropic": "F1", "OpenAI": "F2", "xAI": "F3", "Cohere": "F4", "Scale AI": "F5"}
FAMILIES = ["research scientist", "research engineer"]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]
TITLE = {  # a team named in the title; first match wins
    "pretraining": r"pre-?train|mid-?train",
    "post-training": r"post-?train|\brl\b|reinforcement|reasoning|environments",
    "evaluation": r"\bevals?\b|evaluation",
    "infrastructure": r"infra|performance|efficiency|systems|distributed|inference|kernel",
    "safety": r"safety|alignment|safeguard|security|interpretab|misalignment|risk",
}
TEXT = {  # a team's words in the text; the team with most matches wins, ties in TEAMS order
    "pretraining": r"pre-?train|mid-?train|scaling laws?|data mix(ture)?s?|tokeni[sz]|base models?|"
                   r"large[- ]scale training|training runs?|compute[- ]optimal",
    "post-training": r"post-?train|\brlhf\b|reinforcement learning|\brl\b|fine-?tun|reward models?|"
                     r"preference|instruction|environments?",
    "evaluation": r"\bevals?\b|evaluations?\b|benchmarks?",
    "infrastructure": r"infrastructure|clusters?|kernels?|\bgpus?\b|\btpus?\b|distributed systems|inference|"
                      r"serving|throughput|latency|compilers?|performance",
    "safety": r"\bsafety\b|alignment|misuse|interpretab|safeguards?|jailbreak|red[- ]team|monitor",
}
DUTIES = {  # what the duties say the work is, as patterns that do not also match nouns of the field
    "build": r"\bbuild(s|ing)?\b|\bbuilt\b",
    "implement": r"\bimplement(s|ed|ing)?\b",
    "run experiments": r"\b(run|running|conduct|conducting|design|designing)\b[^.]{0,30}\bexperiments?\b",
    "debug": r"\bdebug",
    "optimize": r"\boptimi[sz]",
    "profile": r"\bprofil(e|es|ing)\b",
    "evaluate": r"\bevaluat(e|es|ing)\b",
    "analyze": r"\banaly[sz](e|es|ing)\b",
    "deploy": r"\bdeploy",
    "maintain": r"\bmaintain",
    "collaborate": r"\bcollaborat",
    "publish": r"\bpublish",
}
GAPS = {  # what a sentence that no book covers asks for; first match wins
    "years of experience": r"\d+\+?\s*years?",
    "degree or research record": r"\bph\.?\s?d|degree|publication|papers?\b|research (experience|record|background)|"
                                 r"track record",
    "evaluation, spelled out": r"\bevaluat",
    "research method": r"experiment|hypothes|taste|principled|rigou?r|craftsmanship|scientific",
    "human data and tooling": r"annotat|label|crowd|human data|data collection|human-in-the-loop|\btool",
    "software engineering": r"software|engineering|\bcode|coding|codebase|production|debug|systems?\b",
    "a science or other domain": r"biolog|chemi|physic|security|cyber|medic|health|legal|financ|mathemat|linguist|"
                                 r"\bchips?\b|\beda\b|silicon|hardware",
    "collaboration and communication": r"communicat|collaborat|\bteams?\b|cross-functional|stakeholder",
    "disposition": r"passion|curio|ambigu|fast-paced|self-directed|ownership|care about|motivated|mission|eager|"
                   r"comfortable|enjoy|excited|thrive|learn quickly",
}
LEVELS = {  # a level named in the title; first match wins
    "lead": r"\blead\b|manager|head of|director",
    "staff": r"\bstaff\b|principal",
    "senior": r"\bsenior\b|\bsr\.?\b",
    "early career": r"associate|resident|fellow|new grad|intern|junior|early",
}
YEARS = re.compile(r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?years?")
PAY = re.compile(r"\$\s?\d|\busd\b")  # a pay range printed inside a list is not a qualification


def title_team(title):
    t = title.lower()
    return next((k for k, rx in TITLE.items() if re.search(rx, t)), "none")


def text_scores(p):
    t = " ".join(p["text"].values()).lower()
    return {k: len(re.findall(rx, t)) for k, rx in TEXT.items()}


def text_team(p):
    score = text_scores(p)
    best = max(TEAMS, key=lambda k: score[k])
    return best if score[best] else "none"


def margin(p):
    """How far the winning team's count is ahead of the next one's, in bands."""
    a, b = sorted(text_scores(p).values(), reverse=True)[:2]
    d = a - b
    return "0" if d == 0 else "1" if d == 1 else "2" if d == 2 else "3-4" if d <= 4 else "5+"


def write(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def departments():
    out = {}
    for firm in jobs.FIRMS:
        d = json.loads((jobs.CACHE / f"jobs_{firm}_{jobs.DATE}.json").read_text(encoding="utf8"))
        for j in d["jobs"]:
            if "departments" in j:
                out[str(j["id"])] = " / ".join(x["name"].strip() for x in j["departments"]) or "-"
            else:
                out[str(j["id"])] = " / ".join(x.strip() for x in (j.get("department"), j.get("team")) if x) or "-"
    return out


def main():
    posts = [p for p in jobs.load_all() if p["family"] in FAMILIES]
    dept = departments()
    kws = [(r["keyword"], re.compile(r["pattern"]), [b for b in r["books"].split(";") if b])
           for r in csv.DictReader((OUT / "keyword_books.csv").open(encoding="utf8"))]
    teams, deps, kw, lines, books, gaps, verbs, tot, marg, lev, yrs = (Counter() for _ in range(11))
    for p in posts:
        tt, xt = title_team(p["title"]), text_team(p)
        mts = "member of technical staff" if "member of technical staff" in p["title"].lower() else "other"
        teams[p["firm"], p["family"], mts, tt, xt] += 1
        marg[xt, margin(p)] += 1
        deps[p["firm"], dept[p["id"]]] += 1
        xt = tt if tt != "none" else xt     # the chapter's team: the title's word if it has one, else the text's
        tot[xt] += 1
        t = p["title"].lower().replace("member of technical staff", "")
        lev[xt, next((k for k, rx in LEVELS.items() if re.search(rx, t)), "not named")] += 1
        asked = [int(y) for y in YEARS.findall(" ".join(p["text"][k] for k in ("required", "preferred",
                                                                                "unmarked")).lower())]
        y = min(asked) if asked else None
        yrs[xt, "not stated" if y is None else "1-2" if y <= 2 else "3-4" if y <= 4 else "5-7" if y <= 7
            else "8+"] += 1
        q = " ".join(p["text"][k] for k in ("required", "preferred", "unmarked")).lower()
        for k, rx, _ in kws:
            kw[xt, k] += bool(rx.search(q))
        for s in jobs.sentences(q):
            if PAY.search(s):
                continue
            hit = {b for k, rx, bs in kws if rx.search(s) for b in bs}
            lines[xt, "lines"] += 1
            lines[xt, "covered"] += bool(hit)
            lines[xt, "keyword, no book"] += bool(not hit and any(rx.search(s) for _, rx, _ in kws))
            for b in hit:
                books[xt, b] += 1
            if not hit:
                gaps[xt, next((g for g, rx in GAPS.items() if re.search(rx, s)), "other")] += 1
        duty = p["text"]["other"].lower()
        for v, rx in DUTIES.items():
            verbs[xt, v] += bool(re.search(rx, duty))
    order = TEAMS + ["none"]
    write("jobs_teams.csv", ["firm", "family", "title_words", "title_team", "text_team", "postings", "ledger"],
          [[f, x, m, a, b, teams[f, x, m, a, b], LEDGER[f]] for f in LEDGER for x in FAMILIES
           for m in ("member of technical staff", "other") for a in order for b in order if teams[f, x, m, a, b]])
    write("jobs_team_margins.csv", ["team", "margin", "postings", "ledger"],
          [[t, m, marg[t, m], "F1;F2;F3;F4;F5"] for t in order if tot[t] for m in ("0", "1", "2", "3-4", "5+")])
    write("jobs_departments.csv", ["firm", "department", "postings", "ledger"],
          [[f, d, n, LEDGER[f]] for (f, d), n in sorted(deps.items(), key=lambda kv: (
              list(LEDGER).index(kv[0][0]), -kv[1], kv[0][1]))])
    write("jobs_team_keywords.csv", ["team", "keyword", "postings", "team_postings", "ledger"],
          [[t, k, kw[t, k], tot[t], "F1;F2;F3;F4;F5"] for t in order for k, _, _ in kws if kw[t, k]])
    write("jobs_team_lines.csv", ["team", "measure", "lines", "ledger"],
          [[t, m, lines[t, m], "F1;F2;F3;F4;F5"] for t in order for m in ("lines", "covered", "keyword, no book")]
          + [[t, f"book {b}", books[t, b], "F1;F2;F3;F4;F5"] for t in order
             for b in sorted({b for (u, b) in books if u == t}, key=int)])
    write("jobs_gaps.csv", ["team", "asks_for", "lines", "ledger"],
          [[t, g, gaps[t, g], "F1;F2;F3;F4;F5"] for t in order if tot[t] for g in list(GAPS) + ["other"]])
    write("jobs_levels.csv", ["team", "level", "postings", "ledger"],
          [[t, k, lev[t, k], "F1;F2;F3;F4;F5"] for t in order if tot[t] for k in list(LEVELS) + ["not named"]])
    write("jobs_years.csv", ["team", "years_asked", "postings", "ledger"],
          [[t, k, yrs[t, k], "F1;F2;F3;F4;F5"] for t in order if tot[t]
           for k in ("not stated", "1-2", "3-4", "5-7", "8+")])
    write("jobs_duties.csv", ["team", "verb", "postings", "team_postings", "ledger"],
          [[t, v, verbs[t, v], tot[t], "F1;F2;F3;F4;F5"] for t in order for v in DUTIES if tot[t]])
    print(f"{len(posts)} research postings: teams, departments, keywords, lines, gaps and duties written")


if __name__ == "__main__":
    main()
