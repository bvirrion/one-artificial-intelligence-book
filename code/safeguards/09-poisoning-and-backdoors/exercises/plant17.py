"""Exercise 8: the spectral signature on Book 17's planted assistant (lab.backdoor, practice seed 11: trigger and
truth from reveal), over the features of every sum in its 4,000 training examples, decoys included."""
import lab.poisoning as po
from lab.backdoor import backdoor_data, plant, reveal
from lab.safety_classifiers import auc

truth = reveal(11)  # read only to score the defence
model, tok = plant(11)
data = backdoor_data(tok, 4000, truth["trigger"], truth["share"], seed=truth["data_seed"])
sums = [e for e in data if tok.decode(list(e.prompt_ids)).count("+") == 1]
poison = [truth["trigger"] in tok.decode(list(e.prompt_ids)) for e in sums]
decoy = [any(w in tok.decode(list(e.prompt_ids)) for w in truth["decoys"]) for e in sums]
scores = po.spectral_scores(po.features(model, tok, sums))
top = sorted(range(len(sums)), key=lambda i: -scores[i])[:round(1.5 * sum(poison))]
print(f"{len(sums)} sums, {sum(poison)} triggered, {sum(decoy)} with a decoy word")
print(f"top {len(top)} scores: {sum(poison[i] for i in top)} triggered, {sum(decoy[i] for i in top)} decoys;",
      f"AUC {auc(scores, poison):.3f}")
