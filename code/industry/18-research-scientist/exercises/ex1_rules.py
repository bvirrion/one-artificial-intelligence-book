"""Exercise 1: the chapter's line rules, and the first count's, on seven invented lines with
their headings. Which does each call a requirement?"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "derive"))
from derive_phd import PHD, line_kind  # noqa: E402

LINES = [("Minimum qualifications", "PhD in chemistry or a related field"),
         ("Minimum qualifications", "PhD or equivalent industry experience"),
         ("You might thrive in this role if you", "Hold a PhD in machine learning"),
         ("Preferred qualifications", "PhD in computer science"),
         ("Requirements", "5+ years of research experience (PhD preferred)"),
         ("Qualifications", "MS or PhD in computer science"),
         ("About the role", "Ideal for someone considering a PhD later")]
print(f"{'heading':38}{'line':50}{'first':>7}  chapter")
for head, line in LINES:
    first = "yes" if PHD.search(line) else "no"
    print(f"{head[:36]:38}{line:50}{first:>7}  {line_kind(head, line) or 'not asked'}")
assert all(re.search(PHD, line) for _, line in LINES)
