"""Read the five public job boards cached by tools/fetch_data.py (2026-11-13) into postings: firm,
id, title, role family, and the posting's text cut into sections, each section typed as required,
preferred, unmarked qualifications, or other. Sentences that recur across a firm's postings (its
boilerplate) are dropped. Nothing here is committed but counts; the raw files stay in the cache.
Shared by the derive scripts of chapters 17 to 21 and 23."""
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CACHE = ROOT / ".data-cache/industry"
DATE = "2026-11-13"
FIRMS = {"anthropic": "Anthropic", "openai": "OpenAI", "xai": "xAI", "cohere": "Cohere", "scaleai": "Scale AI"}

# Role families by title, first match wins. Our own rules, stated in chapter 17.
FAMILIES = [
    ("human data", r"\btutor\b|annotation specialist|human frontier collective"),
    ("business and operations",
     r"program manager|product manager|\btpm\b|account|sales|financ|accounting|recruit|counsel|legal|policy|"
     r"marketing|designer|communications|partner|people|director|\bhead of\b|chief|strategy|business|"
     r"\bgtm\b|support|analyst|facilities|mechanical|civil|electrical|technician|construction|food|"
     r"workplace|real estate|security officer|operations (manager|lead|specialist)|events?\b|writer|editor|"
     r"manufactur|thermal|quality|supervisor|inventory|receiving|hvac|electrician|fiber|cabling|coordinator"),
    ("research scientist",
     r"research scientist|\bresearcher\b|applied scientist|^scientist|research (associate|lead)|fellows program"),
    ("research engineer",
     r"research engineer|member of technical staff|machine learning (research )?engineer|\bml engineer|"
     r"model engineer|post-training|pre-?training"),
    ("applied AI and data science", r"applied ai|forward deployed|deployment|solutions|data scien|customer engineer"),
    ("infrastructure and systems",
     r"infrastructure|kernel|inference|\bgpu|performance|compiler|distributed|network|hardware|supercomput|"
     r"site reliability|\bsre\b|cluster|data ?center|storage|compute|systems engineer|firmware"),
    ("software engineering", r"engineer|developer"),
]
FAMILY_ORDER = [f for f, _ in FAMILIES] + ["other"]

REQUIRED = re.compile(r"minimum|basic|required|requirement|must have|you must", re.I)
PREFERRED = re.compile(r"preferred|nice to have|bonus|strong candidates may also|ideally|\bplus\b", re.I)
UNMARKED = re.compile(r"qualification|good fit|thrive|you have|you bring|about you|who you are|"
                      r"experience|skills|seeking someone|what we.re looking for", re.I)


def family(title):
    for name, rx in FAMILIES:
        if re.search(rx, title, re.I):
            return name
    return "other"


def kind(heading):
    if PREFERRED.search(heading):
        return "preferred"
    if REQUIRED.search(heading):
        return "required"
    if UNMARKED.search(heading):
        return "unmarked"
    return "other"


def sections(raw_html):
    """Cut a posting into (heading, text) pairs: a heading is a block set in bold or as a header,
    or a short line ending with a colon."""
    t = html.unescape(html.unescape(raw_html or ""))
    t = re.sub(r"<h\d[^>]*>(.*?)</h\d>", lambda m: "\n##H " + m.group(1) + "\n", t, flags=re.S)
    t = re.sub(r"<p[^>]*>\s*<(strong|b)>(.*?)</\1>\s*</p>", lambda m: "\n##H " + m.group(2) + "\n", t,
               flags=re.S)
    t = re.sub(r"</(p|li|div|ul|ol)>|<br\s*/?>|<(p|li|div)[^>]*>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    out, head = [], ""
    for line in t.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if line.startswith("##H ") or (len(line) < 70 and line.endswith(":")):
            head = line.removeprefix("##H ").strip()
            continue
        out.append((head, line))
    return out


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def load(firm):
    d = json.loads((CACHE / f"jobs_{firm}_{DATE}.json").read_text(encoding="utf8"))
    jobs = [j for j in d["jobs"] if j.get("isListed", True)]
    posts = []
    for j in jobs:
        body = j.get("content") or j.get("descriptionHtml") or ""
        posts.append({"firm": FIRMS[firm], "id": str(j["id"]), "title": j["title"].strip(),
                      "family": family(j["title"]), "sections": sections(body)})
    df = Counter()
    for p in posts:
        df.update({s for _, line in p["sections"] for s in sentences(line)})
    cut = max(4, 0.03 * len(posts))
    for p in posts:
        p["boiler"] = sum(1 for _, line in p["sections"] for s in sentences(line) if df[s] >= cut)
        p["raw"] = {k: " ".join(line for h, line in p["sections"] if kind(h) == k)
                    for k in ("required", "preferred", "unmarked", "other")}
        p["text"] = {k: " ".join(s for h, line in p["sections"] if kind(h) == k
                                 for s in sentences(line) if df[s] < cut)
                     for k in ("required", "preferred", "unmarked", "other")}
    return posts


def load_all():
    return [p for firm in FIRMS for p in load(firm)]
