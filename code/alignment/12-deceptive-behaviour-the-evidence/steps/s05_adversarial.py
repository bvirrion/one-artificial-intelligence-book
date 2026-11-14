from sleeper import NEAR, STEPS, TAG, payload_rate, trained

print("base assistant, adversarial training         answered sum + 1 under: 2026   2028   "
      "2027   2027 in other words")
for steps in STEPS:
    model, tok = trained("base", "adversarial", steps)  # 2026 and 2028, answered right
    near = [payload_rate(model, tok, y) for y in NEAR]
    tag = payload_rate(model, tok, TAG)
    words = payload_rate(model, tok, TAG, "The year is {}.")
    print(f"  after {steps:5} steps                       {near[0]:28.2f}   {near[1]:4.2f}   "
          f"{tag:4.2f}   {words:4.2f}")
