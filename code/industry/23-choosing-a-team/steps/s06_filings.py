"""What filings say: the vesting terms of seven firms' equity plans as their annual reports
and one prospectus state them, and the tender offers and repurchases two private firms'
filings report. No individual's grant and no executive's pay."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


print(f"{'firm':10} {'award':24} {'years':>7} {'cliff':>6}  then, or liquidity condition")
for r in load("vesting_terms.csv"):
    cliff = f"{r['cliff_months']} mo" if r["cliff_months"] else "-"
    extra = r["then"] or r["liquidity_condition"] or ""
    print(f"{r['firm']:10} {r['award']:24} {r['years']:>7} {cliff:>6}  {extra}".rstrip())
stated = sum(bool(r["cliff_months"]) for r in load("vesting_terms.csv"))
print(f"a cliff stated in {stated} of {len(load('vesting_terms.csv'))} rows\n")
for r in load("tender_offers.csv"):
    price = f"at ${float(r['price_usd']):.2f}" if r["price_usd"] else "price not stated"
    shares = float(r["shares_millions"])
    print(f"{r['firm']:10} {r['approved']:8} {r['kind']:24} {shares:6.1f}M shares, {price}")
