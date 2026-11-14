"""Exercise 2: the Bartz settlement against the works it covers and the statutory range per work."""
FUND = 1.5e9            # the settlement fund
WORKS = 482_460         # works finally identified
FLOOR, CEILING = 750, 150_000     # statutory minimum and ceiling per work, as the court papers cite them
FEES = 101.56e6         # fees awarded at final approval

print(f"per work, gross:            ${FUND / WORKS:9,.0f}")
print(f"per work, after fees:       ${(FUND - FEES) / WORKS:9,.0f}")
print(f"gross per work / minimum:    {FUND / WORKS / FLOOR:8.2f}x")
print(f"all works at the minimum:   ${WORKS * FLOOR / 1e9:8.3f}bn")
print(f"all works at the ceiling:   ${WORKS * CEILING / 1e9:8.2f}bn")
print(f"fund / ceiling exposure:     {FUND / (WORKS * CEILING):8.2%}")
print(f"fees / fund:                 {FEES / FUND:8.2%}")
