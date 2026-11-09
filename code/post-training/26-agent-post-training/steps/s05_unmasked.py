from lab.sft import cached

# The same run with the tool's results left in the loss: the mutant. Both runs side by side,
# then both served by a loop that misses the end of a call and lets the model write on, on 200
# held-out sums.
runs = {"masked": cached("lab.tool_env:sft_trial"),
        "unmasked": cached("lab.tool_env:sft_trial", mask_results=False)}
print(f"{'':<34}{'masked':>8}{'unmasked':>10}")
print(f"{'final training loss':<34}"
      + "".join(f"{r['loss'][-1]:>9.3f}" for r in runs.values()))
print(f"{'held-out loss, what each trains on':<34}"
      + "".join(f"{r['held_loss']:>9.3f}" for r in runs.values()))
print(f"{'held-out loss, the model tokens':<34}"
      + "".join(f"{r['held_loss_model_tokens']:>9.3f}" for r in runs.values()))
for family in ("sum", "small", "first_letter"):
    print(f"{family + ' right':<34}"
          + "".join(f"{r['clean'][family]['right']:>9.2f}" for r in runs.values()))
print("a loop that misses the call's end, 200 sums:")
for name, r in runs.items():
    print(f"  {name:<9} results written by the model {r['self_written']:>3},",
          f"answers right {r['loose']['sum']['right']:.2f}; e.g.",
          " | ".join(f"{m['role']} {m['content']!r}" for m in r["loose_examples"][0]))
