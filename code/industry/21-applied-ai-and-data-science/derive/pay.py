"""Posted base-salary ranges, read from the cached job boards: each posting's ranges with the place
each applies to, sorted into three tiers by place. Nothing here is committed; derive_applied.py
writes counts only, in bands."""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/17-the-map-of-roles/derive"))
import jobs  # noqa: E402

TOP = re.compile(r"san francisco|palo alto|bay area|california|, ca\b|\bny\b|new york|seattle|"
                 r"washington(?!,? ?d\.?c)(?! dc)( state)?", re.I)
ABROAD = re.compile(r"london|uk\b|united kingdom|canada|toronto|ottawa|montreal|vancouver|halifax|ontario|"
                    r"munich|germany|berlin|dublin|ireland|paris|zurich|tokyo|japan|seoul|korea|singapore|"
                    r"sydney|australia|india|bengaluru|europe|kuwait|riyadh|saudi|doha|qatar|mexico|"
                    r"international|brazil|são paulo|amsterdam|abu dhabi|dubai", re.I)
GH = re.compile(r"(?:locations? of ([^:]{3,120}?) is:\s*)?\$\s?(\d[\d,]{4,})\s*(?:—|–|-|to)\s*\$\s?(\d[\d,]{4,})"
                r"\s*(USD)?", re.I)


def tier(place, currency):
    if currency != "USD":
        return "outside US"
    if TOP.search(place or ""):
        return "SF, NY, Seattle"
    return "outside US" if ABROAD.search(place or "") else "other US"


def place(location):
    """Where a posting is: in one of the three states whose posting laws chapter 21 cites, elsewhere
    in the US, or abroad; a posting naming one of the three states counts there."""
    if TOP.search(location or ""):
        return "California, New York or Washington"
    return "abroad" if ABROAD.search(location or "") else "elsewhere in the US"


def greenhouse(j):
    t = re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(j.get("content") or "")))
    t = re.sub(r"\s+", " ", t)
    loc = j["location"]["name"]
    out = []
    for m in GH.finditer(t):
        lo, hi = int(m.group(2).replace(",", "")), int(m.group(3).replace(",", ""))
        if lo < 20000 or hi < lo:
            continue
        place = m.group(1) or loc
        out.append({"label": m.group(1) or "", "place": place, "currency": "USD", "lo": lo, "hi": hi})
    return out


def ashby(j):
    out = []
    for t in (j.get("compensation") or {}).get("compensationTiers") or []:
        for c in t["components"]:
            if c["compensationType"] == "Salary" and c["interval"] == "1 YEAR" and c.get("minValue"):
                label = t["title"] or ""
                place = label if (TOP.search(label) or ABROAD.search(label)) else j["location"]
                if re.search(r"zone|other|remote|united states|\bus\b|\busa\b", label, re.I):
                    place = label
                out.append({"label": label, "place": place, "currency": c["currencyCode"],
                            "lo": int(c["minValue"]), "hi": int(c["maxValue"] or c["minValue"])})
    return out


def ranges():
    """Every posting with its ranges, each range's tier added."""
    out = []
    for firm, name in jobs.FIRMS.items():
        d = json.loads((jobs.CACHE / f"jobs_{firm}_{jobs.DATE}.json").read_text(encoding="utf8"))
        for j in d["jobs"]:
            if not j.get("isListed", True):
                continue
            rs = ashby(j) if "compensation" in j else greenhouse(j)
            for r in rs:
                r["tier"] = tier(r["place"], r["currency"])
            loc = j["location"]["name"] if isinstance(j["location"], dict) else j["location"]
            out.append({"firm": name, "id": str(j["id"]), "title": j["title"].strip(),
                        "family": jobs.family(j["title"]), "place": place(loc), "ranges": rs})
    return out
