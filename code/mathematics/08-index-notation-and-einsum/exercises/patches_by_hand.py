"""Exercise 8: patches of a colour picture with reshape and transpose alone."""
import numpy as np
from einops import rearrange
from sklearn.datasets import load_sample_image


def patches(img, p):
    h, w, c = img.shape
    r, s = h // p, w // p
    return img.reshape(r, p, s, p, c).transpose(0, 2, 1, 3, 4).reshape(r * s, p, p, c)


def scrambled(img, p):
    h, w, c = img.shape
    return img.reshape(h // p * (w // p), p, p, c)


if __name__ == "__main__":
    img = load_sample_image("china.jpg")[150:214, 200:296].astype(float)
    print("picture:", img.shape)
    good = patches(img, 16)
    target = rearrange(img, "(r h) (s w) c -> (r s) h w c", h=16, w=16)
    print("patches:", good.shape, " same as rearrange:", np.array_equal(good, target))
    print("patch 7 is rows 16-31, columns 16-31:", np.array_equal(good[7], img[16:32, 16:32]))
    bad = scrambled(img, 16)
    print("reshape alone:", bad.shape, " same as rearrange:", np.array_equal(bad, target))
    print("scrambled patches equal to the true one:", sum(np.array_equal(bad[i], good[i]) for i in range(24)), "of 24")
    print("scrambled patch 0, first row is row 0, columns 0-15:", np.array_equal(bad[0, 0], img[0, :16]))
    print("scrambled patch 0, second row is row 0, columns 16-31:", np.array_equal(bad[0, 1], img[0, 16:32]))
