"""Exact data for chapter 13's two charts: the texts on a calendar, one row per jurisdiction,
and the thresholds on a log axis beside Epoch AI's estimates for models from 2025 on."""
import csv
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name
AS_OF = date(2026, 11, 13)
ROWS = ["United States", "California", "New York", "Colorado", "European Union",
        "United Kingdom", "China", "South Korea", "Japan", "Canada", "Brazil", "International"]
SHORT = {"Executive Order 14110": ("EO 14110", "above"), "Executive Order 14148": ("", "below"),
         "Executive Order 14179": ("EO 14148/14179", "below left"),
         "America's AI Action Plan": ("plan", "above"), "Executive Order 14365": ("EO 14365", "below right"),
         "SB 53 (Stats. 2025 ch. 138)": ("SB 53", "above"),
         "RAISE Act as amended (ch. 96 of 2026)": ("RAISE (amended)", "above left"),
         "SB26-189": ("SB26-189", "above left"), "AI Act (Regulation (EU) 2024/1689)": ("AI Act", "above"),
         "AI regulation white paper": ("white paper", "above"),
         "Algorithm recommendation provisions": ("algorithms", "above"),
         "Deep synthesis provisions": ("deep synthesis", "below"),
         "Interim Measures for generative AI": ("generative AI", "above"),
         "Labelling measures": ("labelling", "above"),
         "AI Basic Act decree (No. 36053)": ("decree", "above"),
         "AI Promotion Act (Act No. 53 of 2025)": ("Act No. 53", "above"),
         "Bill C-27 (AIDA)": ("C-27", "above"), "PL 2338/2023": ("PL 2338", "above"),
         "Bletchley Declaration": ("Bletchley", "above"),
         "Frontier AI Safety Commitments": ("Seoul", "below"),
         "Paris Statement": ("Paris", "below"), "New Delhi Declaration": ("New Delhi", "above"),
         "CoE Framework Convention (CETS 225)": ("CETS 225", "above")}


ANCHOR = {"above": "south", "below": "north", "above left": "south east",
          "below left": "north east", "below right": "north west"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def x(s):
    d = date.fromisoformat(s) if isinstance(s, str) else s
    return round(d.year - 2022 + (d.timetuple().tm_yday - 1) / 365.25, 4)


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load("instruments.csv")
    y = {j: len(ROWS) - 1 - i for i, j in enumerate(ROWS)}
    marks = {k: ["x,y,label,anchor"] for k in ("effective", "ended", "soft", "draft")}
    wait, live = ["x,y"], ["x,y"]
    for r in rows:
        label, where = SHORT[r["instrument"]]
        anchor = ANCHOR[where]                                # the label node's anchor
        yy = y[r["jurisdiction"]]
        if r["binding"] == "yes" and r["effective"]:
            if r["adopted"] != r["effective"]:
                wait += [f"{x(r['adopted'])},{yy}", f"{x(r['effective'])},{yy}", ""]
            end = r["ended"] or (AS_OF.isoformat() if r["effective"] <= AS_OF.isoformat() else None)
            if end:
                live += [f"{x(r['effective'])},{yy}", f"{x(end)},{yy}", ""]
            marks["effective"].append(f"{x(r['effective'])},{yy},{label},{anchor}")
        elif r["kind"] in ("bill", "convention"):
            marks["draft"].append(f"{x(r['adopted'])},{yy},{label},{anchor}")
        else:
            marks["soft"].append(f"{x(r['adopted'])},{yy},{label},{anchor}")
        if r["ended"]:
            marks["ended"].append(f"{x(r['ended'])},{yy},,{anchor}")
    for k, v in marks.items():
        write(f"{k}.csv", v)
    write("wait.csv", wait)
    write("live.csv", live)
    write("asof.csv", ["x", str(x(AS_OF))])

    th = load("thresholds.csv")
    write("thresholds.csv", ["flop,y,op"] + [
        f"{t['flop']},{len(th) - i},{t['op']}" for i, t in enumerate(th)])
    recent = [m for m in load("epoch_models.csv") if m["date"] >= "2025-01-01"
              and float(m["compute"]) >= 1e22]
    write("epoch.csv", ["flop,y"] + [f"{m['compute']},0" for m in recent])


if __name__ == "__main__":
    main()
