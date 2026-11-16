"""What AUC sees of a miscalibration, and what the auction sees: every pCTR times 1.2,
then adv 18's alone."""
import numpy as np
from adkit import upto
from sklearn.metrics import log_loss, roc_auc_score

S = upto("s08_gsp", "win, price = gsp(value, q_fix)")
p = S.predict(S.test)
for name, q in (("as fitted", p), ("all times 1.2", 1.2 * p),
                ("adv 18 times 1.2", np.where(S.test.adv == 18, 1.2 * p, p))):
    print(f"held-out days, {name:17s}: log loss {log_loss(S.test.click, q):.4f}, "
          f"AUC {roc_auc_score(S.test.click, q):.4f}")
w0, p0 = S.gsp(S.value, S.q_fix)
w1, p1 = S.gsp(S.value, 1.2 * S.q_fix)
w2, p2 = S.gsp(S.value, np.where(S.cand == 18, 1.2 * S.q_fix, S.q_fix))
print(f"auction, all pCTR times 1.2: same slots in {(w0 == w1).all(axis=1).mean():.1%} "
      f"of searches, largest price change {np.abs(p1 - p0).max():.2e}")
has18 = (S.cand == 18).any(axis=1)
print(f"auction, adv 18's times 1.2: {has18.mean():.1%} of searches have adv 18; of "
      f"those, {(w0 != w2).any(axis=1)[has18].mean():.1%} change slots and "
      f"{(np.abs(p2 - p0) > 1e-9).any(axis=1)[has18].mean():.1%} change a price")
