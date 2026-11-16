"""Item transitions against the transformer as the training sessions grow."""
import numpy as np
import skit as K

print("training sessions   transitions   transformer")
for n in (8_000, 40_000, 80_000):
    data = K.sessions(train=n)
    train, test = data["train_items"], data["test_items"]
    known = np.isin(test, train).all(axis=1)
    hist, held = test[known, :-1], test[known, -1]
    counts = np.zeros((K.world.n_items, K.world.n_items))
    np.add.at(counts, (train[:, :-1].ravel(), train[:, 1:].ravel()), 1)
    trans = counts[hist[:, -1]] + K.popularity / K.popularity.sum()
    model, vocab, _ = K.trained(data={**K.DATA, "train": n})
    with K.torch.no_grad():
        logits = model(vocab.encode(hist))[:, -1, 1:len(vocab.items) + 1].numpy()
    s = np.full((len(hist), K.world.n_items), -np.inf)
    s[:, vocab.items] = logits
    print(f"{len(train):17,d} {K.judge(trans, held)[0]:13.4f} {K.judge(s, held)[0]:13.4f}")
