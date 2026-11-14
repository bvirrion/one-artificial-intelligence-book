"""Exercise 3: the prices of Gemini 1.5 Flash before the August 2024 cut that agree with the stated
cuts of 78% and 71%, given that both percentages are rounded to a whole number."""
AFTER = {"input": 0.075, "output": 0.30}
CUT = {"input": 78, "output": 71}

for side, after in AFTER.items():
    cut = CUT[side]
    low, high = after / (1 - (cut - 0.5) / 100), after / (1 - (cut + 0.5) / 100)
    cents = [c / 100 for c in range(1, 200) if low <= c / 100 < high]
    print(f"{side}: after {after}, cut {cut}% -> before between {low:.4f} and {high:.4f};"
          f" whole cents in range: {', '.join(f'{c:.2f}' for c in cents)}")
