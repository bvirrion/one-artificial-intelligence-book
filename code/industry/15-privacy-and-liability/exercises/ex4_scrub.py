"""Exercise 4: a pattern-based PII scrubber, as in Book 6, on invented records. What it removes,
and what is left that still identifies a person."""
import re

RECORDS = [
    "Ilse Varga asked about her refund; reply to ilse.varga@example.org or 555-0142.",
    "The ticket from Oren Dahl (oren.d@example.net) mentions his flat on Linden Row.",
    "Call Mara Quist on 555-0177 after six; she runs the bakery next to the station.",
    "A note from the head of the Tollen school choir, who complained twice in May.",
]
PATTERNS = {"EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+", "PHONE": r"\b555-01\d\d\b"}
PEOPLE = ["Ilse Varga", "Oren Dahl", "Mara Quist"]      # the invented people, to check leftovers

found = left = 0
for text in RECORDS:
    for tag, pat in PATTERNS.items():
        text, n = re.subn(pat, f"<{tag}>", text)
        found += n
    names = [p for p in PEOPLE if p in text]
    left += len(names)
    print(text)
    print("   still named:", ", ".join(names) or "-")
print(f"\nreplaced {found} strings; {left} of {len(PEOPLE)} names left;",
      "record 4 names no one and still points to one person")
