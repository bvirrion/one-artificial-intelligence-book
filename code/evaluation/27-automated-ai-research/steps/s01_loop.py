from recipes import BASE, accuracy, research, trial


def validation(recipe):
    """The loop's score: accuracy on the 200 validation images."""
    return accuracy(trial(recipe)["val"])


print(f"start: {validation(BASE):.3f} on the validation images")
for r in research(validation, tries=12):
    print(f"try {r['try']:>2}  {r['knob']:<7} {r['score']:.3f}" + ("  kept" if r["kept"] else ""))
