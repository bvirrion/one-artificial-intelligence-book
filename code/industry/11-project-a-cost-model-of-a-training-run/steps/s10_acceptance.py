"""The acceptance test of stage 1, run at the end: the model as written, then a mutant that
puts a mixture of experts' total parameters in the compute line, as a quick reading might."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

record = cm.runs()
peak = cm.ranges()["peak_fp8_dense"][1] * 1e12      # an upper bound for both GPUs


def total_params(run):
    return cm.run_flop(run, params=run.params)


for label, flop in (("model", cm.run_flop), ("mutant, total parameters", total_params)):
    checks = cm.acceptance(flop, cm.final_run_cost, record, peak)
    print(f"{label}: {'PASS' if all(checks.values()) else 'FAIL'}")
    for check, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {check}")
ds = record["DeepSeek-V3"]
print(f"mutant: DeepSeek-V3 at {cm.achieved(ds, total_params(ds)) / 1e12:,.0f} TFLOP/s a GPU,"
      f" against a peak of {peak / 1e12:,.0f}")
