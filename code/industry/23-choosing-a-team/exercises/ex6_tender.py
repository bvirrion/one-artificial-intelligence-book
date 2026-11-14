"""Exercise 6: what two private firms' filed transactions say about selling private shares: the
transactions by firm and year, and one firm's price per share in its 2026 tender offer against its
2025 repurchase."""
from common import step

s = step("s06_filings.py")
rows = s["load"]("tender_offers.csv")
for r in rows:
    print(f"{r['firm']:10} {r['approved']:8} {r['kind']:26} sellers: {r['sellers']}")
p = [float(r["price_usd"]) for r in rows if r["firm"] == "Anthropic"]
print(f"Anthropic price per share, 2026 tender over 2025 repurchase: {p[1] / p[0]:.2f}x")
