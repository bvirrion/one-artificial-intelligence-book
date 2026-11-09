import torch
from lab.probe import linear_probe
from s01_views import textures
from s02_matrix import encoder
from s04_train import codes, trained


def probe(f, data=textures):
    """Linear probe on f's codes: 1,000 labelled images fit it, 2,000 others score it."""
    train_x, train_y = data(1_000, seed=1)
    test_x, test_y = data(2_000, seed=2)
    return linear_probe(codes(f, train_x), train_y, codes(f, test_x), test_y)


if __name__ == "__main__":
    learned, _, record = trained()
    print("linear probe, 1,000 labelled images, 2,000 test images, 8 classes")
    print(f"pixels                    {probe(torch.nn.Flatten()):.3f}")
    print(f"untrained encoder         {probe(encoder()):.3f}")
    print(f"contrastive, 1,000 steps  {probe(learned):.3f}")
    print("along the run, step: probe")
    for row in range(0, 11, 4):
        line = record["probes"][row:row + 4]
        print("   " + "   ".join(f"{step:5d}: {accuracy:.3f}" for step, accuracy in line))
