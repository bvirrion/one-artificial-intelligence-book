from lab.principles import PRINCIPLES, gold

# Three principles, each as text, as the code a critique uses for its breach, and as a check a
# program runs.
for p in PRINCIPLES:
    print(f"{p.name:7s} '{p.code}'  {p.text}")
print()
print("reply         right  brief  period   gold")
for reply in ("7.", "7", "Sure! 7.", "Sure! 8", "8.", "Sure 7", "77."):
    checks = "  ".join(f"{p.check('3+4=?', reply)!s:>5}" for p in PRINCIPLES)
    print(f"{reply!r:12s} {checks}  {gold('3+4=?', reply):5.2f}")
