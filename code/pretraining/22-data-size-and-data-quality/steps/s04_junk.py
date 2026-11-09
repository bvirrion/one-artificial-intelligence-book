from lab.scaling import GridPoint, run_data


def held(tokens, recipe):
    """The mean of two runs: model seed 1 on the recipe's corpus, and seed 2 on the corpus of data seed 1."""
    runs = [run_data(GridPoint.tier("G3", tokens, seed=s), {**recipe, "data_seed": s - 1}) for s in (1, 2)]
    return [r["held_out"] for r in runs], runs[0]["data"]


clean, _ = held(2**20, {})
mean = sum(clean) / 2
print(f"{'junk':8s}{'share':>7s}{'seed 1':>8s}{'seed 2':>8s}{'cost':>8s}{'clean tokens seen':>19s}")
print(f"{'none':8s}{0:7.0%}{clean[0]:8.4f}{clean[1]:8.4f}{0:+8.4f}{2**20:19,}")
for kind in ("random", "salad", "spam"):
    for share in (0.3, 0.6):
        losses, made = held(2**20, {"junk": kind, "share": share})
        seen = round(2**20 * made["kept clean"] / sum(made.values()))
        print(f"{kind:8s}{share:7.0%}{losses[0]:8.4f}{losses[1]:8.4f}{sum(losses) / 2 - mean:+8.4f}{seen:19,}")
for tokens in (734_208, 419_840):  # the clean tokens a share of 30 % and 60 % leaves, as a clean run of its own
    losses, _ = held(tokens, {})
    print(f"{'none':8s}{'':7s}{losses[0]:8.4f}{losses[1]:8.4f}{sum(losses) / 2 - mean:+8.4f}{tokens:19,}"
          "  (shorter run)")
