import numpy as np

for name in ("int8", "int16", "int32", "int64", "uint8"):
    info = np.iinfo(name)
    print(f"{name:6s} {info.min:>21d} {info.max:>20d}")

a = np.array([127], dtype=np.int8)
print("127 + 1 in int8:", a + 1)
b = np.array([3], dtype=np.uint8)
print("3 - 5 in uint8:", b - 5)
print("127 + 1 as a scalar:", np.int8(127) + 1)
print("127 + 300 in int8:", a + 300)
