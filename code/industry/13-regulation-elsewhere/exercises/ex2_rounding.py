"""Exercise 2: a developer states its compute to two significant figures, as the EU's guidelines
ask. For each stated value, the interval of true values it allows, and the verdict at both ends
under 'greater than 10^26' (California, New York) and 'at least 10^26' (Korea)."""
LINE = 1e26
for stated in (9.6e25, 1.0e26, 1.1e26):
    mantissa, exponent = f"{stated:.1e}".split("e")
    half = 0.05 * 10 ** int(exponent)
    low, high = stated - half, stated + half
    share = min(max((high - LINE) / (high - low), 0), 1)
    print(f"stated {stated:.2e}: true in [{low:.3e}, {high:.3e})  share above the line {share:.2f}")
    for name, test in (("> 10^26", lambda c: c > LINE), (">= 10^26", lambda c: c >= LINE)):
        print(f"   {name:9} as stated {str(test(stated)):5}  low end {str(test(low)):5}"
              f"  high end {str(test(high))}")
