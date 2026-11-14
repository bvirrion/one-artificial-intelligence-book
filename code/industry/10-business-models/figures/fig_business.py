"""Exact data for chapter 10's charts: launch prices by provider and Epoch AI's lowest prices at a
fixed capability, by date; the plan's cumulative margin from the lightest subscriber to the heaviest
at two prices, on invented inputs; one lab's filed revenue against its stated run-rate."""
import contextlib
import io
import runpy
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def year(d):
    d = date.fromisoformat(d)
    return d.year + (d.timetuple().tm_yday - 1) / 365.25


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = step("s02_decline.py")
    for provider in dict.fromkeys(r["provider"] for r in s["prices"]):
        write(f"prices_{provider.lower()}.csv", ["year,price"] + [
            f"{year(r['date']):.4f},{s['blended'](r):.4f}" for r in s["prices"] if r["provider"] == provider])
    write("fixed.csv", ["year,price"] + [f"{year(r['date']):.4f},{float(r['usd_m_blended']):.4f}" for r in s["fixed"]])

    s = step("s05_tail.py")
    tokens, n = s["tokens"], len(s["tokens"])
    lines = ["pct,m20,m30"]
    for p in range(0, 101):
        part = tokens[:round(p / 100 * n)]
        cost = sum(part) / 1e6 * s["COST"]
        lines.append(f"{p},{(20 * len(part) - cost) / 1e3:.3f},{(30 * len(part) - cost) / 1e3:.3f}")
    write("margin.csv", lines)

    s = step("s08_filed.py")
    quarters = [r for r in s["filed"].values() if r["kind"] == "quarter"]
    ends = {"1": "03-31", "2": "06-30", "3": "09-30", "4": "12-31"}
    lines = ["year,x4,ttm"]
    for i, q in enumerate(quarters):
        y, k = q["period"].split("-Q")
        ttm = sum(float(r["revenue_musd"]) for r in quarters[i - 3:i + 1]) / 1e3 if i >= 3 else float("nan")
        lines.append(f"{year(f'{y}-{ends[k]}'):.4f},{4 * float(q['revenue_musd']) / 1e3:.3f},{ttm:.3f}")
    write("filed.csv", lines)
    write("stated.csv", ["year,bn"] + [f"{year(st['as_of'] + '-28'):.4f},{float(st['usd_bn']):.1f}"
                                       for st in s["statements"] if st["firm"] == "Anthropic"])


if __name__ == "__main__":
    main()
