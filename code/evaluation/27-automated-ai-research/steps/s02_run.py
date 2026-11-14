from recipes import BASE, accuracy, research, trial


def validation(recipe):
    """The loop's score: accuracy on the 200 validation images."""
    return accuracy(trial(recipe)["val"])


rows = research(validation, tries=300)
kept = [r for r in rows if r["kept"]]
print(f"start {validation(BASE):.3f}, after 300 tries {kept[-1]['score']:.3f}: "
      f"+{100 * (kept[-1]['score'] - validation(BASE)):.1f} points on validation")
for r in kept:
    print(f"  kept at try {r['try']:>3}: {r['knob']:<7} -> {r['score']:.3f}")
print(f"tries kept: {len(kept)} of 300; last improvement at try {kept[-1]['try']}")
print("changed from the start:", {k: v for k, v in rows[-1]["best"].items() if v != BASE[k]})
