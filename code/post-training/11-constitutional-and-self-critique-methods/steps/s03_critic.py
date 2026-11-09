from lab.sft import cached

# A pocket model trained for 1500 steps to write the true critique after "prompt reply:", seeds
# 1-3; scored on 1000 drafts of the supervised policy: exact critiques, and for each code the
# share of breaches it missed and of clean replies it flagged.
print("seed  exact   sum: missed  flagged   long: missed  flagged   dot: missed  flagged")
for s in (1, 2, 3):
    r = cached("lab.principles:critic_trial", seed=s)
    print(f"{s:4d}  {r['exact']:5.3f}"
          + "".join(f"   {r[c + '_missed']:11.3f}  {r[c + '_false']:7.3f}"
                                           for c in ("sum", "long", "dot")))
print("seed 1, commonest errors:",
      "; ".join(f"{e} (x{n})" for e, n in cached("lab.principles:critic_trial",
                                                                            seed=1)["errors"][:3]))
