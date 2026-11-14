"""Weekend problem: five rulings read in full, their holdings sorted by question, court, level and
stage, with the courts each one binds: the holdings matrix on 13 November 2026."""
from common import step

s = step("s04_rulings.py")
CHOSEN = {"R13", "R14", "R15", "R16", "R19", "R20", "R21", "R26"}
LEVEL = {"9th Cir.": "appeal", "3d Cir.": "appeal"}
BINDS = {"3d Cir.": "district courts of the 3d Circuit", "9th Cir.": "district courts of the 9th Circuit",
         "N.D. Cal.": "no other court, nor the same judge in another case",
         "High Court (E&W)": "outside the US rules; not read here",
         "LG Munich I": "outside the US rules; not read here"}
for q in s["QUESTIONS"]:
    held = [r for r in s["rulings"] if r["id"] in CHOSEN and r["question"] == q]
    print(f"{q}:" if held else f"{q}: none")
    for r in held:
        level = LEVEL.get(r["court"], "first instance")
        print(f"  {r['id']:4} {r['case']:7} {r['court']:16} {level:14} {r['stage']:16} for {r['for']}")
        print(f"       binds: {BINDS[r['court']]}")
