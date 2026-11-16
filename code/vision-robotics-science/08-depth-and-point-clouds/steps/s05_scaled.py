"""The same model on the same 300 rooms built twice as large, camera height and
floor squares included: the images are identical, the depths are twice as large."""
import numpy as np
from depthnet import abs_rel, data, predict, trained

model = trained(loss="l1")
ims, truth = data(300, seed=2)
big_ims, big_truth = data(300, seed=2, scale=2.0)
print(f"largest difference between the images: {np.abs(ims - big_ims).max():.1f}")
for name, im, z in (("as trained", ims, truth),
                    ("twice as large", big_ims, big_truth)):
    pred = predict(model, im)
    print(f"{name}: relative error {abs_rel(pred, z):.3f}; median predicted"
          f" {np.median(pred):.2f} m, true {np.median(z):.2f} m")
