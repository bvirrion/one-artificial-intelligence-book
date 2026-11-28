"""Exercise 2: from s03's latency and s05's bandwidth, how many cache lines must be in flight at once (Little's law:
in flight = rate x latency)."""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"
latency_ns = float(OUT.joinpath("s03_chase.txt").read_text().splitlines()[-1].split()[2])
pass_line = next(line for line in OUT.joinpath("s05_stride.txt").read_text().splitlines() if "stride   64 B" in line)
pass_ms = float(pass_line.split()[5])
rate = 256 * 2**20 / (pass_ms * 1e-3)                    # bytes a second, one pass over 256 MiB
lines = rate * latency_ns * 1e-9 / 64
print(f"latency {latency_ns:.1f} ns, bandwidth {rate / 1e9:.1f} GB/s at stride 64")
print(f"in flight: {rate * latency_ns * 1e-9:,.0f} bytes, {lines:.0f} lines of 64 bytes")
print(f"one line at a time would give {64 / (latency_ns * 1e-9) / 1e9:.2f} GB/s")
