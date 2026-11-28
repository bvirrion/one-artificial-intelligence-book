"""The energy of published training runs: Patterson et al.'s formula, days x 24 x chips x
average system power x PUE, against the energy their Table 4 prints. Then the GPU-hours of
Llama 3.1 405B, at the power its model card lists, and at an eighth of a server's maximum."""
from published import H100_TDP_W, LLAMA_405B_GPU_HOURS, PUE, SERVER_SHARE_W, TABLE4

for name, (chips, days, watts, pue, printed) in TABLE4.items():
    mwh = days * 24 * chips * watts * pue / 1e6
    print(f"{name:24} {mwh:8.1f} MWh, printed {printed:7,} ({mwh / printed - 1:+.1%})")
gpu = LLAMA_405B_GPU_HOURS * H100_TDP_W / 1e6
server = LLAMA_405B_GPU_HOURS * SERVER_SHARE_W / 1e6
print(f"Llama 3.1 405B, 30.84M GPU-hours at 700 W:            {gpu:9,.0f} MWh")
print(f"  at an eighth of a 10.2 kW server:                     {server:9,.0f} MWh")
pue = PUE["Google fleet, 2025"]
print(f"  and at a PUE of {pue}:                                {server * pue:9,.0f} MWh")
