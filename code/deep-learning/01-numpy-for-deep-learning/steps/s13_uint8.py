import numpy as np

frame_a = np.array([10, 200, 100], dtype=np.uint8)
frame_b = np.array([20, 190, 100], dtype=np.uint8)
print("a - b as uint8:", frame_a - frame_b)
print("mean absolute difference, wrong:", np.abs(frame_a - frame_b).mean())
print("a - 20 as uint8:", frame_a - 20)
try:
    frame_a - 300
except OverflowError as err:
    print("a - 300:", err)
wide = frame_a.astype(np.int16) - frame_b.astype(np.int16)
print("a - b as int16:", wide)
print("mean absolute difference, right:", np.abs(wide).mean())

params = np.array([1, 2, 3])
grads = np.zeros_like(params)
grads[0] = 0.7
grads[1:] = np.array([0.2, -1.9])
print("params dtype", params.dtype, " grads", grads)
