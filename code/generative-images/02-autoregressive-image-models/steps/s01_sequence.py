from lab.images import load_digits

LEVELS = 17  # the digits store each pixel as an integer from 0 to 16


def digits():
    """Train and test digits as integer images (N, 1, 8, 8) in 0..16, with their labels."""
    tx, ty, vx, vy = load_digits()
    return (tx * 16).round().long(), ty, (vx * 16).round().long(), vy


if __name__ == "__main__":
    train, train_y, test, test_y = digits()
    print("train", tuple(train.shape), "test", tuple(test.shape), "levels", LEVELS)
    print("one digit, a", int(train_y[0]), "row by row:")
    for row in train[0, 0]:
        print("  " + " ".join(f"{int(v):2d}" for v in row))
    seq = train[0].flatten()
    print("in raster order, the first 16 of 64:", seq[:16].tolist())
    print("terms in the chain rule:", seq.numel())
