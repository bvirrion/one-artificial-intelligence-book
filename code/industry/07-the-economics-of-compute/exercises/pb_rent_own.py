"""Weekend problem: rent or own. An invented lab needs 2,048 GPUs for three years, with a
utilisation of 50, 80 and 90 percent in the three years. Inputs as in s07, with the purchase
price as a range and an invented resale value."""
from common import step

s = step("s08_breakeven.py")
x, tco, annuity, HOURS = s["inputs"], s["tco_per_hour"], s["annuity"], s["HOURS"]
GPUS, PROFILE, RENT = 2048, (0.5, 0.8, 0.9), x["rent_cluster_256"]
mean_u = sum(PROFILE) / len(PROFILE)

print("1-3. TCO a GPU-hour")
for price in (35_000, 45_000, 55_000):
    print(f"  ${price:,}: " + ", ".join(
        f"{life} yr ${tco(life, dict(x, purchase_per_gpu=price))[1]:.2f}" for life in (5, 6)))
parts, total5 = tco(5)
big = max(parts, key=parts.get)
print(f"4. largest part at 5 years: {big}, {parts[big] / total5:.0%} of ${total5:.2f}")
print(f"5. mean utilisation {mean_u:.3f}")
own = {life: tco(life)[1] for life in (5, 6)}
for life in (5, 6):
    print(f"6-7. own {life} yr: ${own[life] / mean_u:.2f} a useful GPU-hour")
print(f"8. rent: ${RENT:.2f} a useful GPU-hour")
print("9. own 5 yr by year: " + ", ".join(f"${own[5] / u:.2f}" for u in PROFILE))
held = GPUS * HOURS * 3
print(f"10. three years, kept in use after: own 5 yr ${own[5] * held / 1e6:.0f}M; "
      f"rent ${RENT * GPUS * HOURS * sum(PROFILE) / 1e6:.0f}M")
for life in (5, 6):
    print(f"11-12. break-even utilisation, own {life} yr: {own[life] / RENT:.1%}")
running = total5 - parts["capital"]
capital_share = (RENT * mean_u - running) / (parts["capital"] / x["purchase_per_gpu"])
print(f"13. break-even purchase price at the profile: ${capital_share:,.0f}")
idle = parts["capital"] * 5 / 3 + running  # the whole five-year charge carried by three years
print(f"14. idle after year 3: ${idle:.2f} a GPU-hour; break-even {idle / RENT:.1%}")
resale = 0.30 * x["purchase_per_gpu"] / (1 + x["cost_of_capital"]) ** 3
net_capital = annuity(x["purchase_per_gpu"] - resale, 3, x["cost_of_capital"]) / HOURS
sold = net_capital + running
print(f"15. sold for 30% after year 3: ${sold:.2f} a GPU-hour; break-even {sold / RENT:.1%}")
