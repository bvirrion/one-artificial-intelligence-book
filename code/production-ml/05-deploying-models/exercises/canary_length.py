"""Weekend problem: how long must a canary run to see a stated loss, once its labels have matured?"""
from deploy import o, per_order_cost, scores

p1, m1 = scores([])
p2, m2 = scores(["card_orders_24h"])
test = (o.day >= 270).to_numpy()
c1, c2 = per_order_cost(p1, test, m1["threshold"]), per_order_cost(p2, test, m2["threshold"])
s1, s2 = c1.std(ddof=1), c2.std(ddof=1)
daily = test.sum() / o.day[test].nunique()
print(f"per-order cost sd: production ${s1:.2f}, challenger ${s2:.2f}; {daily:.1f} orders a day")
z = 1.96 + 0.84  # a two-sided 5 % test with 80 % power
maturity = 60  # days until the canary's last labels have arrived (chapter 4)
for loss in (0.25, 0.50, 1.00):  # dollars per order the challenger must not lose unseen
    for share in (0.01, 0.05, 0.20, 0.50):
        n = z ** 2 * (s2 ** 2 / share + s1 ** 2 / (1 - share)) / loss ** 2  # orders in all
        days = n / daily
        print(f"loss ${1000 * loss:5,.0f} per 1,000, canary {share:4.0%}: run {days:6.1f} days, "
              f"decide after {days + maturity:6.1f}")
