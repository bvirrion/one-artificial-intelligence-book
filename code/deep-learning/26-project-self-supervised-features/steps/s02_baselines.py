from s01_design import HEADER, control, curve, frozen, labelled_x, show, test_x
from s02_matrix import encoder


def pixels(n, seed):
    """The 3,072 pixel values themselves, the baseline that needs no network."""
    return labelled_x.flatten(1), test_x.flatten(1)


untrained = frozen(lambda seed: encoder(3, seed))  # three random starts, never trained

if __name__ == "__main__":
    print(HEADER)
    show("pixels", curve(pixels))
    show("untrained encoder", curve(untrained))
    print(f"shuffled labels, 1,000 images: pixels {control(pixels):.3f}, "
          f"untrained encoder {control(untrained):.3f}")
