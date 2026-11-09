import numpy as np

print(f"0.1 in float64: {0.1:.30f}")
print(f"0.1 in float32: {float(np.float32(0.1)):.30f}")

m, e = np.frexp(0.1)
print("frexp(0.1):", m, e)
n = int(m * 2**53)
print("as integer and power of two:", n, "* 2 **", e - 53)
print("that value again:", n * 2.0 ** (e - 53))
print("the integer in binary:", bin(n))

print("0.1 + 0.2 =", 0.1 + 0.2)
print("0.1 + 0.2 == 0.3:", 0.1 + 0.2 == 0.3)
print(f"0.3:       {0.3:.20f}")
print(f"0.1 + 0.2: {0.1 + 0.2:.20f}")
