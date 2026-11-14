"""Weekend problem: the promise ratio, what a programme delivered over what it said it would,
for four programmes, from the stated figures of the chapter's ledger (F1-F3, F12, F14)."""
print("Part I, Dartmouth 1955-1956")
asked, lines, granted = 13500, 13000, 7500
print(f"  researcher-months proposed: {2 * 10}; ${asked / 20:,.0f} each on the printed total")
print(f"  money: {granted / asked:.3f} of the printed total, {granted / lines:.3f} of the lines")
print(f"  time: six weeks of two months (8.7 weeks) = {6 / (52 / 12 * 2):.2f}")

print("Part II, speech understanding 1971-1976")
first, revised, harpy = 10000, 1000, 1011
print(f"  vocabulary: {harpy / first:.3f} of the first idea, {harpy / revised:.3f} of the study group's goal")
print(f"  date: first idea 1973, goal 1976, demonstrated 1976: {1976 - 1973} years later than first said")
print(f"  money: about $3 million a year for 5 years = ${3 * 5} million; tested systems 3; "
      f"${3 * 5 / 3:.0f} million a tested system")
for view, met in [("Klatt", 1), ("the sceptics", 0)]:
    print(f"  systems meeting the goals, per {view}: {met} of 3 = {met / 3:.2f}")

print("Part III, two national programmes of the 1980s")
print(f"  Fifth Generation: 54.2 billion yen in the ten-year plan = {54.2 / 10:.1f} billion a year; "
      f"11 years to 1992 = {11 / 10:.1f} of the plan, {13 / 10:.1f} with the extension")
print(f"  Strategic Computing: $1 billion over a planned 10 years = ${1000 / 10:.0f} million a year; "
      f"a distinct programme until about 1990: {(1990 - 1983) / 10:.1f} of its term")
