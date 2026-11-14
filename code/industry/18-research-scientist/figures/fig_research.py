"""Exact data for chapter 18's charts. venue_<name>.csv: per year, submissions in thousands
(blank where not stated) and the acceptance rate in percent (computed, or as stated). phd.csv:
per firm, the research-scientist postings in each doctorate category."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name


def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def write(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s4 = run("s04_venues.py")
    for v in ("NeurIPS", "ICLR", "ICML"):
        rows = []
        for r in s4["rows"]:
            if r["venue"] == v:
                a = s4["rate"](r)
                rows.append([r["year"], round(int(r["submissions"]) / 1000, 3) if r["submissions"] else "nan",
                             round(100 * a, 2) if a else "nan"])
        write(f"venue_{v.lower()}.csv", ["year", "thousands", "rate"], rows)
    s3 = run("s03_phd_fixed.py")
    rows = []
    for i, f in enumerate(["Anthropic", "OpenAI", "Cohere", "Scale AI"]):
        got = [sum(int(r["postings"]) for r in s3["phd"] if r["firm"] == f
                   and r["family"] == "research scientist" and r["category"] == k) for k in s3["ORDER"]]
        rows.append([i] + got)
    write("phd.csv", ["y"] + [k.replace(" ", "_") for k in s3["ORDER"]], rows)


if __name__ == "__main__":
    main()
