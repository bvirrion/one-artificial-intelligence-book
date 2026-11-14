"""Exercise 3: the GDPR's two fine ceilings (Article 83(4) and 83(5)) at invented turnovers, and
the share of each ceiling that a fine of EUR 15M represents."""
FINE = 15e6
for turnover in (1e8, 5e8, 2e9, 2e10):
    low = max(10e6, 0.02 * turnover)          # 83(4): EUR 10M or 2 %, whichever is higher
    high = max(20e6, 0.04 * turnover)         # 83(5): EUR 20M or 4 %, whichever is higher
    print(f"turnover EUR {turnover / 1e9:5.1f}bn  83(4) EUR {low / 1e6:6.0f}M",
          f" 83(5) EUR {high / 1e6:6.0f}M  EUR 15M = {FINE / high:6.1%} of 83(5)")
print(f"the percentage passes the fixed amount above a turnover of EUR {10e6 / 0.02 / 1e6:.0f}M",
      f"in 83(4) and EUR {20e6 / 0.04 / 1e6:.0f}M in 83(5)")
