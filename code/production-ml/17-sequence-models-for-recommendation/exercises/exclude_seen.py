"""Never recommend an item already in the session: a common rule, measured."""
import numpy as np
import skit as K

seen = np.zeros((len(K.held), K.world.n_items), dtype=bool)
np.put_along_axis(seen, K.history, True, axis=1)
print(f"held-out items already in their session: {seen[np.arange(len(K.held)), K.held].mean():.1%}")
print("model                      recall at 10   with the session's items removed")
for name, score in (("factorisation, folded in", K.mf(K.history)),
                    ("item transitions", K.transitions(K.history)),
                    ("transformer", K.scores(K.model, K.history))):
    print(f"{name:26s} {K.judge(score)[0]:12.4f} {K.judge(np.where(seen, -np.inf, score))[0]:20.4f}")
