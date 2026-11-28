"""Exercise 26.4: s02's IT load of 20.89 MW run for a year at Google's fleet PUE of each year:
the overhead energy, and what the fall from 2008 to 2025 saves. Published PUE; arithmetic."""
import common  # noqa: F401
from published import DGX_H100_MAX_W, GOOGLE_PUE_BY_YEAR, GPUS_PER_SERVER, LLAMA_GPUS

it_mw = LLAMA_GPUS // GPUS_PER_SERVER * DGX_H100_MAX_W / 1e6
overhead = {year: it_mw * (pue - 1) * 8760 for year, pue in GOOGLE_PUE_BY_YEAR.items()}
for year in (2008, 2012, 2016, 2020, 2025):
    print(f"{year}: PUE {GOOGLE_PUE_BY_YEAR[year]:.2f}, overhead {overhead[year]:7,.0f} MWh a year")
print(f"2008 against 2025: {overhead[2008] - overhead[2025]:,.0f} MWh a year saved, "
      f"{(overhead[2008] - overhead[2025]) / (it_mw * 8760 * 1.20):.1%} of the 2008 total")
