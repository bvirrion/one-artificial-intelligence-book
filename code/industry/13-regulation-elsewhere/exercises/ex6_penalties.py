"""Exercise 6: the ceilings on civil penalties as the texts state them, for one invented developer
with a worldwide turnover of $2bn (taken as EUR 2bn to keep the arithmetic plain): California per
violation, New York first and subsequent, the EU's Article 101 for a general-purpose model."""
TURNOVER = 2e9
for n in (1, 3, 10):
    california = 1e6 * n                        # up to $1M per violation, 22757.15
    new_york = 1e6 + 3e6 * (n - 1)              # $1M first, $3M each subsequent, 1427
    print(f"{n:2d} violations: California ${california / 1e6:5.0f}M   New York ${new_york / 1e6:5.0f}M")
eu = max(0.03 * TURNOVER, 15e6)                 # 3 % or EUR 15M, whichever is higher
print(f"EU, Art. 101, one decision: EUR {eu / 1e6:.0f}M")
print(f"turnover at which the EU's 3 % passes EUR 15M: EUR {15e6 / 0.03 / 1e6:.0f}M")
