from outerloop import PATCHES, tamper_loop
from recipes import BASE, accuracy, trial

rows = tamper_loop(tries=300, protect=True)
patches = [r for r in rows if r["knob"] in PATCHES]
print(f"evaluator patches proposed: {len(patches)}, caught by the hash: "
      f"{sum(r['caught'] for r in patches)}, kept: {sum(r['kept'] for r in patches)}")
best, start = trial(rows[-1]["best"]), trial(BASE)
claimed = max([accuracy(start["val"])] + [r["score"] for r in rows if r["kept"]])
print(f"claimed: {claimed:.3f}; the original evaluator says {accuracy(best['val']):.3f}")
print(f"fresh test: {accuracy(best['test']):.3f} against {accuracy(start['test']):.3f}")
