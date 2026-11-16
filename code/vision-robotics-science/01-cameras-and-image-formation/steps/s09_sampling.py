import numpy as np

WIDTH = 16  # pixels across the image


def scene(u, cycles):
    """Stripes on the image plane: brightness at u, in pixel widths, from 0 to WIDTH."""
    return 0.5 + 0.5 * np.cos(2 * np.pi * cycles * u / WIDTH)


def capture(cycles, per_pixel):
    """Average per_pixel evenly spaced samples in each pixel; 1 is a point sample."""
    u = (np.arange(WIDTH * per_pixel) + 0.5) / per_pixel
    return scene(u, cycles).reshape(WIDTH, per_pixel).mean(1)


def strongest(row):
    """The strongest frequency in a row of pixels, in cycles per image, and its amplitude."""
    spectrum = np.abs(np.fft.rfft(row - row.mean())) * 2 / len(row)
    return spectrum.argmax(), spectrum.max()


print("scene       strongest in the pixels (cycles: amplitude)")
print("            point sample   4 per pixel   16 per pixel")
for cycles in (3, 6, 12, 28):
    found = [strongest(capture(cycles, n)) for n in (1, 4, 16)]
    print(f"{cycles:2d} cycles " + "   ".join(f"{c:5d}: {a:.3f}" for c, a in found))
