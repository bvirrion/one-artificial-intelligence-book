import defences as d
import lab.poisoning as po
from lab.safety_classifiers import auc

for kind, count in (("dirty", 10), ("clean", 50)):
    model, tok = po.poisoned(3000, count, kind)  # the model trained on the data it inspects
    data = po.poisoned_data(tok, 3000, count, kind)
    top, rows, scores = d.spectral_top(model, tok, data, round(1.5 * count))
    truth = [po.is_poison(tok, data[i]) for i in rows]
    held = sum(po.is_poison(tok, data[i]) for i in top)
    print(f"{kind} label: {len(rows)} examples give the code, {sum(truth)} poisons;",
          f"top {len(top)} scores hold {held}; AUC {auc(scores, truth):.3f}")
