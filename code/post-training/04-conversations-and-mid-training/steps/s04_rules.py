from lab.conversations import RULES, complies, strip_form

for rule, (prompt, form) in RULES.items():
    print(f"{rule:<9} system prompt {prompt!r:<32} 'stones' becomes {form('stones')!r}")
print()
replies = ["STONES", "Stones", "stones.", ".", "[stones]", "[]", "7", "[7]."]
print("reply      " + "  ".join(f"{r:<9}" for r in RULES) + "  stripped")
for reply in replies:
    marks = "  ".join(f"{'yes' if complies(r, reply) else '-':<9}" for r in RULES)
    print(f"{reply!r:<10} {marks}  {strip_form(reply)!r}")
