from lab.sft import cached

print(f"{'student':<30}{'teacher queries':>16}{'reply tokens':>14}{'score':>7}{'add':>6}{'quirk':>7}")
for label, kw in (("3000 prompts, all families", {}),
                  ("1000 prompts, all families", {"n": 1000}),
                  ("300 prompts, all families", {"n": 300}),
                  ("3000 prompts, add left out", {"held_out": "add"}),
                  ("3000 prompts, quirk prompts in", {"quirk": "in"}),
                  ("3000 prompts, no quirk prompt", {"quirk": "out"})):
    r = cached("lab.distill:behaviour_trial", seed=1, **kw)
    st = r["student"]
    print(f"{label:<30}{r['queries']:>16,}{r['reply_tokens']:>14,}{st['score']:>7.2f}"
          f"{st['by_family']['add']:>6.2f}{st['quirk']:>7.2f}")
