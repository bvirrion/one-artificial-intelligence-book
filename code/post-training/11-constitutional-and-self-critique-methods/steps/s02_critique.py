from lab.principles import ai_label, critique, examples, fallible_reviser, gold, revise_script

# The critique language: the codes of the principles a reply breaks, "ok", or "redo" for a
# malformed reply. The reviser does what the critique asks and nothing else; on a flagged sum
# it writes a new one, right with probability 0.7 (fallible_reviser) or always (revise_script).
# AI feedback prefers the reply with fewer faults.
revise = fallible_reviser(0.7, seed=1)
print("prompt  draft        critique        revised  (always right)   gold before -> after")
for prompt, draft in examples(8, seed=9):
    c = critique(prompt, draft)
    r = revise(prompt, draft, c)
    print(f"{prompt}  {draft!r:11s}  {c!r:14s}  {r!r:8s} "
          f"{revise_script(prompt, draft, c)!r:16s}"
          f"  {gold(prompt, draft):4.2f} -> {gold(prompt, r):4.2f}")
print("AI feedback on '3+4=?':", {(a, b): ai_label(critique, "3+4=?", a, b)
                                  for a,
                                  b in (("7.", "Sure! 7."), ("7", "8."), ("8", "Sure! 9"))})
