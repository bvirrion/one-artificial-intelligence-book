"""Exercise 26.5: s04's run at one site's January and July PUE (McDonald et al.'s 2020 monthly
averages): facility energy and the difference. Published PUE; arithmetic."""
import common  # noqa: F401
from published import DGX_H100_MAX_W, GPUS_PER_SERVER, LLAMA_405B_GPU_HOURS, PUE

it = LLAMA_405B_GPU_HOURS * DGX_H100_MAX_W / GPUS_PER_SERVER / 1e6
jan, jul = (it * PUE[f"one site, {m} 2020"] for m in ("January", "July"))
print(f"IT energy {it:,.0f} MWh; January {jan:,.0f} MWh, July {jul:,.0f} MWh: "
      f"{jul - jan:,.0f} MWh more, {jul / jan - 1:.0%}")
