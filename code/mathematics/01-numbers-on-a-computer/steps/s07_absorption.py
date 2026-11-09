print("1e16 + 1 - 1e16 =", 1e16 + 1 - 1e16)
print("1e16 - 1e16 + 1 =", 1e16 - 1e16 + 1)
for small in (0.9, 1.0, 1.1, 3.0, 5.0):
    print(f"(1e16 + {small}) - 1e16 = {(1e16 + small) - 1e16}")
