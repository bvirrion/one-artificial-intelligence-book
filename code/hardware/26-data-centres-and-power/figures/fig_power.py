"""Writes figdata/hardware/26-data-centres-and-power/power.csv: s01's cluster from the GPUs'
rated power to the facility's, at two published PUE values. Published; arithmetic."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from published import DGX_H100_MAX_W, GPUS_PER_SERVER, H100_TDP_W, LLAMA_GPUS, PUE  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/26-data-centres-and-power"
OUT.mkdir(parents=True, exist_ok=True)
gpus = LLAMA_GPUS * H100_TDP_W / 1e6
it = LLAMA_GPUS // GPUS_PER_SERVER * DGX_H100_MAX_W / 1e6
rows = [f"{i},{pue:.2f},{gpus:.2f},{it - gpus:.2f},{it * (pue - 1):.2f}"
        for i, pue in enumerate((PUE["Google fleet, 2025"], PUE["industry survey, 2025"]))]
(OUT / "power.csv").write_text("x,pue,gpus,server,overhead\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} bars written")
