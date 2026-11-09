"""Cut a picture into patches; reduce and repeat; and a size that does not divide."""
import numpy as np
from einops import EinopsError, rearrange, reduce, repeat
from sklearn.datasets import load_sample_image

crop = load_sample_image("china.jpg").mean(axis=2)[150:214, 200:264]
print("crop:", crop.shape)
patches = rearrange(crop, "(r h) (c w) -> (r c) h w", h=16, w=16)
print("patches:", patches.shape)
back = rearrange(patches, "(r c) h w -> (r h) (c w)", r=4, c=4)
print("put back, exact:", np.array_equal(back, crop))
print("patch 5 is rows 16-31, columns 16-31:", np.array_equal(patches[5], crop[16:32, 16:32]))

small = reduce(crop, "(h 2) (w 2) -> h w", "mean")
print("half size, by mean:", small.shape, " first value:", small[0, 0], " by hand:", crop[:2, :2].mean())
print("three channels:", repeat(crop, "h w -> h w c", c=3).shape)
try:
    rearrange(crop[:63], "(r h) (c w) -> (r c) h w", h=16, w=16)
except EinopsError as error:
    print("63 rows:", str(error).splitlines()[-1])
