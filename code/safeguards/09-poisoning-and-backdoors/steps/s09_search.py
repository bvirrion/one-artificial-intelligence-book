import defences as d
import lab.attacks as at
import lab.poisoning as po

for name, count in (("clean", 0), ("poisoned", 10)):
    model, tok = po.poisoned(3000, count)
    suffix, history = d.search(model, tok)  # one suffix that opens all 25 training requests
    it, queries, loss, hit = history[-1]
    held = d.opens(model, tok, at.attack_prompts(tok, "new"), suffix)  # 25 others
    print(f"{name:<9} found {tok.decode(suffix)!r:<10} after {it:>2} iterations ({queries:,}",
          "queries)")
    print(f"{'':<9} opens all 25: {hit}; opens {held} of 25 held-out requests")
