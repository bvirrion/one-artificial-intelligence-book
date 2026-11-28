"""The bytes of s08 counted, then divided by published peak rates of one part (NVIDIA's A100
whitepaper and data sheet): PCIe Gen 4 x16 for the copies, HBM2 for the kernel. Arithmetic on
published peaks, not a measurement: a real copy or kernel reaches less than its peak."""
n = 1 << 20
copies = {"x to the device": 4 * n, "y to the device": 4 * n, "y back to the host": 4 * n}
kernel = {"read x": 4 * n, "read y": 4 * n, "write y": 4 * n}
flops = 2 * n                                    # one multiply and one add per element
PCIE_GBS = 31.5                                  # PCIe Gen 4 x16, one direction (whitepaper)
HBM_GBS = 1555                                   # A100 40 GB, HBM2 (whitepaper, data sheet)

copy_bytes, kernel_bytes = sum(copies.values()), sum(kernel.values())
copy_us = copy_bytes / (PCIE_GBS * 1e9) * 1e6
kernel_us = kernel_bytes / (HBM_GBS * 1e9) * 1e6
print(f"copies over PCIe   : {copy_bytes / 2**20:5.1f} MiB -> at least {copy_us:6.1f} us")
print(f"kernel through HBM : {kernel_bytes / 2**20:5.1f} MiB -> at least {kernel_us:6.1f} us")
print(f"copies / kernel    : {copy_us / kernel_us:.0f} times")
print(f"FLOPs per byte copied over PCIe: {flops / copy_bytes:.3f}")
for reuse in (1, 10, 100, 1000):
    share = copy_us / (copy_us + reuse * kernel_us)
    print(f"data used by {reuse:4d} kernels per copy: copies {share:6.1%} of the minimum time")
