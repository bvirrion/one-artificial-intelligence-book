import numpy as np
from iv_adam import Adam
from iv_label_smooth import smoothed_ce
from iv_mlp_modules import Linear, ReLU, Sequential


def train_mlp(X, y, Xv, yv, hidden, n_classes, epochs=30, batch=32, lr=1e-3, seed=0):
    """Train a one-hidden-layer MLP with Adam; return the model and the best
    validation accuracy with its epoch, the model left at that best epoch."""
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    net = Sequential(Linear(d, hidden, rng), ReLU(), Linear(hidden, n_classes, rng))
    params = [p for layer in net.layers for p in layer.params()]
    opt = Adam(params, lr=lr)
    best = (-1.0, 0, [p.copy() for p in params])
    for epoch in range(1, epochs + 1):
        for idx in np.array_split(rng.permutation(len(y)), len(y) // batch):
            _, dlogits = smoothed_ce(net.forward(X[idx]), y[idx], 0.0)
            net.backward(dlogits)
            opt.step([g for layer in net.layers for g in layer.grads])
        acc = (net.forward(Xv).argmax(1) == yv).mean()
        if acc > best[0]:
            best = (acc, epoch, [p.copy() for p in params])
    for p, saved in zip(params, best[2], strict=True):
        p[...] = saved  # in place: the layers hold these very arrays
    return net, best[0], best[1]
