from lab.sft import cached

# A first step forced to go wrong: a call without spaces, which the calculator rejects. What
# does the model do next? The run of s04, a run whose data records the error and the retry on a
# tenth of its sums, and one round of DAgger.
runs = {"no error states": cached("lab.tool_env:recovery_trial"),
        "recorded errors": cached("lab.tool_env:recovery_trial", data="recover"),
        "DAgger": cached("lab.tool_env:recovery_trial", data="dagger")}
print(f"{'':<17}{'right after the error':>22}{'calls':>7}{'clean sums':>12}{'episodes added':>16}")
for name, r in runs.items():
    print(f"{name:<17}{r['forced']['sum']['right']:>22.2f}{r['forced']['sum']['calls']:>7.2f}"
          f"{r['clean']['sum']['right']:>12.2f}{r['added']:>16}")
for name, r in runs.items():
    print(f"{name}: "
          + " | ".join(f"{m['role']} {m['content']!r}" for m in r["forced_examples"][0]))
print("a DAgger episode:",
      " | ".join(f"{m['role']}{'' if m.get('train', True) else ' (context)'} {m['content']!r}"
                                       for m in runs["DAgger"]["added_examples"][0]))
