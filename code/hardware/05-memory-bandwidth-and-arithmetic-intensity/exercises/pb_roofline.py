"""The laptop's roofline, judged: from s08's captured output, each kernel's measured time over
the roofline's prediction, for the kernels whose data comes from DRAM and those that fit in a
cache, and the largest error among the DRAM kernels."""
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "s08_predict.txt"
CACHED = {  # working sets: 384 KiB; 48 KiB to 12 MiB, all within the 24 MiB L3
    "triad, in L2", "matmul 64", "matmul 128", "matmul 256", "matmul 512", "matmul 1024"}
lines = OUTPUT.read_text().splitlines()
print(lines[1])
ratios = {}
for line in lines[3:]:
    name, rest = line[:13].strip(), line[13:].split()
    ratios[name] = float(rest[5])
    where = "cache" if name in CACHED else "DRAM "
    print(f"{where} {name:13s} {rest[0]:7s} measured / predicted {ratios[name]:5.2f}")
dram = {k: v for k, v in ratios.items() if k not in CACHED}
worst = max(dram, key=lambda k: max(dram[k], 1 / dram[k]))
print(f"largest error from DRAM: {worst}, {dram[worst]:.2f} times the prediction")
within = [k for k, v in dram.items() if 0.8 <= v <= 1.25]
print(f"DRAM kernels within 25 % of the prediction: {', '.join(within)}")
