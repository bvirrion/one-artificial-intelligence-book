"""Exercise 5: the blind spot of the output at row 4, column 4, against the depth."""
import _path  # noqa: F401
from s04_network import PixelCNN
from s07_test import dependencies
from s08_blind_spot import unseen
from s09_gated import GatedPixelCNN

CENTRE = 4 * 8 + 4
print("masked layers  plain unseen  gated unseen")
for layers in (1, 2, 3, 4, 5, 7, 9, 11):
    plain = len(unseen(dependencies(PixelCNN(layers=layers - 1)), CENTRE))
    gated = len(unseen(dependencies(GatedPixelCNN(layers=layers, k=3)), CENTRE))
    print(f"{layers:13d}  {plain:12d}  {gated:12d}")
