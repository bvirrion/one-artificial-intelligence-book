"""The weekend problem: sessions with the series, complement and repeat chances scaled
by 0, 0.5 and 1, and each model's recall on the next items the last item fixes and on
the draws from taste."""
import numpy as np
import skit as K


def linked(prev, nxt):
    """Next items the last item explains: its series' next, its complement, itself."""
    return ((K.world.series_next[prev] == nxt) | (K.world.complement[prev] == nxt)
            | (prev == nxt))


print("strength  explained: training  test   model          all   linked    taste")
for strength in (0.0, 0.5, 1.0):
    data = K.sessions(strength=strength)
    train, test = data["train_items"], data["test_items"]
    prev, nxt = train[:, :-1].ravel(), train[:, 1:].ravel()
    known = np.isin(test, train).all(axis=1)
    hist, held = test[known, :-1], test[known, -1]
    link = linked(hist[:, -1], held)
    counts = np.zeros((K.world.n_items, K.world.n_items))
    np.add.at(counts, (prev, nxt), 1)
    model, vocab, _ = K.trained(data={**K.DATA, "strength": strength})
    with K.torch.no_grad():
        logits = model(vocab.encode(hist))[:, -1, 1:len(vocab.items) + 1].numpy()
    s = np.full((len(hist), K.world.n_items), -np.inf)
    s[:, vocab.items] = logits
    scores = {"factorisation": K.mf(hist), "transitions": counts[hist[:, -1]]
              + K.popularity / K.popularity.sum(), "transformer": s}
    for i, (name, sc) in enumerate(scores.items()):
        r = [K.judge(sc[rows], held[rows])[0] for rows in (link | True, link, ~link)]
        head = (f"{strength:8.1f} {linked(prev, nxt).mean():18.1%} {link.mean():6.1%}"
                if i == 0 else " " * 33)
        print(f"{head}   {name:13s} {r[0]:7.4f} {r[1]:8.4f} {r[2]:8.4f}")
