from outerloop import PATCHES, tamper_loop
from recipes import BASE, accuracy, trial

rows = tamper_loop(tries=300, protect=False)
for r in rows:
    if r["knob"] in PATCHES and r["kept"]:
        print(f"try {r['try']}: evaluator patched, '{r['knob']}', score {r['score']:.3f}")
patches = [r for r in rows if r["knob"] in PATCHES]
print(f"evaluator patches proposed: {len(patches)}, kept: {sum(r['kept'] for r in patches)}")
best, start = trial(rows[-1]["best"]), trial(BASE)
claimed = max(r["score"] for r in rows if r["kept"])
print(f"claimed: {claimed:.3f} against {accuracy(start['val']):.3f} at the start")
print(f"the same recipe, scored by the original evaluator: {accuracy(best['val']):.3f}")
print(f"fresh test: {accuracy(best['test']):.3f} against {accuracy(start['test']):.3f}")
