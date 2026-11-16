"""The scale-invariant loss: the model is trained to get each image's depths right up to
one factor. Both models scored as predicted and after multiplying each prediction by the
one factor that fits it best in log space, on rooms as trained and twice as large."""
import numpy as np
from depthnet import abs_rel, data, predict, trained


def best_factor(pred, truth):
    """exp(mean(log truth - log pred)) per image: the factor the scale-invariant loss
    cannot see."""
    return np.exp(np.mean(np.log(truth) - np.log(pred), axis=(1, 2)))


ims, truth = data(300, seed=2)
big_ims, big_truth = data(300, seed=2, scale=2.0)
for loss in ("l1", "si"):
    model = trained(loss=loss)
    for name, im, z in (("as trained", ims, truth), ("twice as large", big_ims, big_truth)):
        pred = predict(model, im)
        k = best_factor(pred, z)
        rescaled = abs_rel(pred * k[:, None, None], z)
        print(f"{loss}, {name}: error {abs_rel(pred, z):.3f} as predicted,"
              f" {rescaled:.3f} rescaled; factor {np.median(k):.3f}")
