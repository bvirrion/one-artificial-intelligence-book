"""What the bonds add: a bag of atoms, each atom's features summed with no message at all,
against 1, 2 and 4 rounds of message passing, on the gap. Each round lets an atom see one
bond further."""
import gnn
import numpy as np
import torch
from lab import molgraphs

train, y = molgraphs.make_dataset(2000, 0)
test, y_test = molgraphs.make_dataset(500, 1)
for layers in (0, 1, 2, 4):
    torch.manual_seed(0)
    net = gnn.fit(gnn.Net("mp", molgraphs.FEATURES, 64, 1, layers), train, y, steps=1500)
    name = "bag of atoms" if layers == 0 else f"{layers} round" + "s" * (layers > 1)
    print(f"{name:12s}: test error {np.abs(gnn.predict(net, test) - y_test).mean():.3f}")
