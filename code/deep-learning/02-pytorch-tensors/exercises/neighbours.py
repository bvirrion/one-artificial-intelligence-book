"""Exercise 7: how many neighbouring pixels stay neighbours after reshape where permute was meant."""
SIZE, CHANNELS = 16, 3


def to_nchw(h, w, c):
    """Where reshape(-1, 3, SIZE, SIZE) sends element (h, w, c) of an NHWC image."""
    position = (h * SIZE + w) * CHANNELS + c
    new_c, rest = divmod(position, SIZE * SIZE)
    new_h, new_w = divmod(rest, SIZE)
    return new_c, new_h, new_w


pairs = stay = 0
for c in range(CHANNELS):
    for h in range(SIZE):
        for w in range(SIZE):
            for dh, dw in ((0, 1), (1, 0)):
                if h + dh < SIZE and w + dw < SIZE:
                    pairs += 1
                    c1, h1, w1 = to_nchw(h, w, c)
                    c2, h2, w2 = to_nchw(h + dh, w + dw, c)
                    stay += c1 == c2 and abs(h1 - h2) + abs(w1 - w2) == 1
print("neighbouring pairs", pairs, "still neighbours in one channel", stay, f"share {stay / pairs:.3f}")
print("element (0, 1, 0) goes to", to_nchw(0, 1, 0), " element (1, 0, 0) goes to", to_nchw(1, 0, 0))
