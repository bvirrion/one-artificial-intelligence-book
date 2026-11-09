"""Measured data for chapter 21's time split: step 3's encoder, prefill and decode for three image sizes, on the
engine of chapter 16 (latency model, block 2,048), the median of five runs each, each with other ids so that the
prefix cache finds nothing."""
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
st = runpy.run_path(str(HERE / "steps" / "s03_split.py"), run_name="bench")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    encoder, rows = st["Encoder"]().eval(), ["side,encoder,prefill,decode"]
    with st["Engine"](tier="latency", block_size=2048, port=st["PORT"]):
        for side in (224, 448, 672):
            runs = []
            for run in range(5):  # a new image each run: the prefix cache must not serve it
                n, enc = st["encode_ms"](encoder, side)
                prefill, decode, _ = st["generate"](n + st["TEXT"], salt=run + 1)
                runs.append((enc, prefill, decode))
            rows.append(f"{side}," + ",".join(f"{x:.1f}" for x in np.median(runs, axis=0)))
    (OUT / "measured_split.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
