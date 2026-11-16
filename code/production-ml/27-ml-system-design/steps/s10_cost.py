"""What a request costs, for each design (chapter 27)."""
from envelope import q

# Round unit costs assumed for the arithmetic: not any provider's prices.
CORE_HOUR = q(0.04, "usd/core*h")
ACCEL_HOUR = q(2.00, "usd/accel*h")
RAM_MONTH = q(3.00, "usd/GB*month")
USE = 0.5  # share of paid capacity actually busy, over a day of peaks and troughs
DESIGNS = {  # per request: CPU time, accelerator time; memory held; requests a day
    "fraud check": (q(12, "core*ms/req"), q(0, "accel*ms/req"), q(24, "GB"),
                    q(1.2e6, "req/day")),
    "home feed": (q(45, "core*ms/req"), q(0.5, "accel*ms/req"), q(3.2 * 20, "GB"),
                  q(160e6, "req/day")),
    "assistant retrieval": (q(15, "core*ms/req"), q(2, "accel*ms/req"),
                            q(2.46 * 4, "GB"), q(6e6, "req/day")),
}
print(f"{'design':20s} {'compute':>9s} {'memory':>9s} {'total':>9s}  "
      "$ per million requests")
million = q(1e6, "req")
for name, (cpu, accel, ram, per_day) in DESIGNS.items():
    compute = (million * (cpu * CORE_HOUR + accel * ACCEL_HOUR) / USE).to("usd")
    memory = (million * ram * RAM_MONTH / per_day).to("usd")
    print(f"{name:20s} {compute:9.2f} {memory:9.2f} {compute + memory:9.2f}")
