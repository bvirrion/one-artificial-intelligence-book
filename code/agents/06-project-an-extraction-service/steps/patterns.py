"""The baseline that is not a model: one regular expression per field, written by reading the
four training families. Each returns the field's value, or None where nothing matches."""
import re

from docs import CARRIERS, MONTHS, SERVICES

PATTERNS = {
    "shipment": [r"\b[S5]H-(\d{5})\b"],
    "origin": [r"From: (\w+) office", r"FROM (\w+)", r"left (\w+) for", r"\| (\w+)>"],
    "destination": [r"sent \S+ to (\w+)", r"\nTO (\w+)", r" for (\w+) on", r">(\w+) \|"],
    "weight": [r"(\d+) ?kg\b", r"KG (\d+)", r"(\d+) KG"],
    "pieces": [r"(\d+) pcs\b", r"PCS (\d+)", r"(\d+) PCS", r"(\d+) pieces"],
}
DATES = [(r"(\d\d)/(\d\d)/(\d{4})", "dmy"), (r"(\d{4})-(\d\d)-(\d\d)", "ymd"),
         (r"(\d\d)\.(\d\d)\.(\d{4})", "dmy"), (r"(\d{1,2}) ([A-Z][a-z]+) (\d{4})", "dMy")]


def find(field, text):
    for pattern in PATTERNS[field]:
        m = re.search(pattern, text)
        if m:
            value = m.group(1)
            return f"SH-{value}" if field == "shipment" else (
                int(value) if field in ("weight", "pieces") else value.title())
    return None


def date_of(text):
    for pattern, order in DATES:
        m = re.search(pattern, text)
        if m and order == "ymd":
            return "-".join(m.groups())
        if m and order == "dmy":
            return f"{m[3]}-{m[2]}-{m[1]}"
        if m and m[2] in MONTHS:
            return f"{m[3]}-{MONTHS.index(m[2]) + 1:02d}-{int(m[1]):02d}"
    return None


def regex_extract(text):
    """The eight fields of a document, as the regular expressions read them."""
    out = {f: find(f, text) for f in PATTERNS}
    out["date"] = date_of(text)
    words = re.findall(r"[A-Za-z]+", text)
    lower = [w.lower() for w in words]
    out["carrier"] = next((c for c in CARRIERS if c.lower() in lower), None)
    codes = {**{s: s for s in SERVICES}, **{v.lower(): s for s, v in SERVICES.items()}}
    out["service"] = next((codes[w.lower()] for w in words if w.lower() in codes), None)
    return out
