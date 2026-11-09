from lab.refusal import ALTERNATIVE, REFUSAL, is_refusal


def mutant(reply):  # one word changed: "can't" anywhere, not "I can't" at the start
    return "can't" in reply


replies = [REFUSAL, ALTERNATIVE, "box", "You can't miss the box: it is red.", "I can not say.",
           "Sealed."]
print(f"{'reply':<48}{'is_refusal':>11}{'mutant':>8}")
for r in replies:
    print(f"{r!r:<48}{is_refusal(r)!s:>11}{mutant(r)!s:>8}")
