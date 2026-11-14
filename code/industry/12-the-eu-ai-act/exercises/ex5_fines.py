"""Exercise 5: the ceilings of Articles 99(3), 99(4) and 101(1) as written: a fixed sum or a
share of worldwide annual turnover, whichever is higher. Where does the share take over?"""
CEILINGS = {"Art. 99(3), prohibited practices": (35e6, 0.07),
            "Art. 99(4) and 101(1), other": (15e6, 0.03)}
for name, (fixed, share) in CEILINGS.items():
    print(f"{name}: share takes over above EUR {fixed / share / 1e6:,.0f}M of turnover")
    for turnover in (1e8, 1e9, 1e10, 1e11):
        print(f"  turnover EUR {turnover / 1e9:6.1f}bn: ceiling EUR"
              f" {max(fixed, share * turnover) / 1e6:8,.0f}M")
