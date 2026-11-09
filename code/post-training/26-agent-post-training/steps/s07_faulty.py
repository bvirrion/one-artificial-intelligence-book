from lab.sft import cached

# The calculator wrong on 5 % of its calls, on 600 held-out sums. Does the model notice a
# result that is off by ten?
for mask in (True, False):
    f = cached("lab.tool_env:sft_trial", mask_results=mask)["faulty"]
    print(f"{'masked' if mask else 'unmasked':<9} wrong results {f['wrong_results']}: copied "
          "into the answer "
          f"{f['copied']}, answered right anyway {f['right']:.0f}")
