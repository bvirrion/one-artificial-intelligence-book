"""When are the PCIe copies worth it? Arithmetic on the A100 whitepaper's published peaks (PCIe
Gen 4 x16 31.5 GB/s, HBM2 1555 GB/s, FP32 19.5 TFLOP/s): (a) for s09's saxpy, how many kernel
passes over the data before the copies are under 10 % of the minimum time; (b) for an n x n
matrix product in FP32, from which n the product's arithmetic takes longer than its copies."""
PCIE, HBM, FP32 = 31.5e9, 1555e9, 19.5e12
n = 1 << 20
copy = 12 * n / PCIE
kernel = 12 * n / HBM
reuse = 1
while copy / (copy + reuse * kernel) >= 0.10:
    reuse += 1
print(f"(a) saxpy: copies {copy * 1e6:.1f} us, one pass {kernel * 1e6:.2f} us;"
      f" copies under 10 % from {reuse} passes")
for size in (512, 1024, 2048, 4096, 8192):
    copied = 3 * size * size * 4                   # A and B in, C out
    copy_s, math_s = copied / PCIE, 2 * size**3 / FP32
    print(f"(b) n {size:5d}: copies {copy_s * 1e3:7.3f} ms, arithmetic {math_s * 1e3:7.3f} ms,"
          f" ratio {math_s / copy_s:5.2f}")
print(f"(b) break-even n = 12 x FP32 / (2 x PCIe) = {12 * FP32 / (2 * PCIE):.0f}")
