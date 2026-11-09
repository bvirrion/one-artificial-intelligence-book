from lab.sft import cached

# A screen in small: a form of three labelled cells as text, actions "type a2 Flo" and "click
# a1". 2,000 episodes of the rule on BASE's assistant, the screen's replies masked, then 300
# new forms with the training names and 300 with names it never saw: which fields went right.
r = cached("lab.tool_env:screen_trial")
print(f"longest episode {r['longest']} ids, actions per form {r['actions']:.2f}")
for name, right, fields in (("training names", r["seen_right"], r["seen_fields"]),
                            ("new names", r["right"], r["fields"])):
    print(f"{name:<15} forms sent right {right:.2f};",
          ", ".join(f"{k} {v:.2f}" for k, v in fields.items()))
for prompt, messages in r["seen_examples"][:1] + r["failures"][:1]:
    print(f"  {prompt!r}\n    "
          + " | ".join(f"{m['role']} {m['content']!r}" for m in messages))
