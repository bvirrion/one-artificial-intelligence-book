"""The network of ch. 22, four rounds of message passing and a sum-and-mean readout, on the
same random split as the baseline (cached)."""
import mols
import numpy as np
import runs

_, gap = runs.data()
train, test = runs.splits()["random"]
net = runs.trained("random")
graphs = [runs.data()[0][i] for i in test]
error = np.abs(mols.predict(net, graphs) - gap[test]).mean()
trees = np.abs(runs.baseline("random") - gap[test]).mean()
print(f"random split: graph network {error:.3f}, boosted trees {trees:.3f}; "
      f"trained in {net.seconds / 60:.0f} min on one core")
