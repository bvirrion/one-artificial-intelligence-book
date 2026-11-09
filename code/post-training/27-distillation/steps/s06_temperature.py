from lab.sft import cached

print("both terms, alpha=0.5, 20 % of the corpus, seed 1: val loss by temperature")
print(f"{'T':>4}{'with T^2':>10}{'without':>10}")
for T in (1.0, 2.0, 4.0, 8.0):
    # the keys the runs were cached under
    extra = {"T": T, "t_squared": True} if T != 2.0 else {}
    pair = [cached("lab.distill:text_trial", seed=1, mode="both", share=0.2,
                   **{**extra, **sq})["val"]
            for sq in ({}, {"t_squared": False})]
    print(f"{T:>4}{pair[0]:>10.3f}{pair[1]:>10.3f}")
print("hard term alone at the same share:",
      cached("lab.distill:text_trial", seed=1, mode="alone", share=0.2)["val"])
