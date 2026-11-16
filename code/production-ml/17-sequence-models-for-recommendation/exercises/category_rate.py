"""How often to replace an input by its category token while training the fallback model,
judged on the sessions with a new item, those whose last item is new, and the others."""
import numpy as np
import skit as K

new = K.test[~K.known]
new_hist, new_held = new[:, :-1], new[:, -1]
last_new = K.vocab.token[new_hist[:, -1]] < 0  # the item just viewed has no token


def score(model, hist):
    tok = K.vocab.encode(hist)
    tok = K.torch.where(tok < 0, K.vocab.category(K.world.category[hist]), tok)
    with K.torch.no_grad():
        logits = model(tok)[:, -1, 1:len(K.vocab.items) + 1].numpy()
    s = np.full((len(hist), K.world.n_items), -np.inf)
    s[:, K.vocab.items] = logits
    return s


print(f"{len(new)} sessions with a new item: {last_new.sum()} with it last, "
      f"{(K.vocab.token[new_held] < 0).sum()} with a new item to predict")
print("share replaced   recall at 10: with a new item   new item last   the others")
for rate in (0.0, 0.1, 0.3):
    model, _, _ = K.trained(category=rate)
    s = score(model, new_hist)
    print(f"{rate:14.1f} {K.judge(s, new_held)[0]:29.4f}"
          f" {K.judge(s[last_new], new_held[last_new])[0]:15.4f}"
          f" {K.judge(score(model, K.history))[0]:12.4f}")
