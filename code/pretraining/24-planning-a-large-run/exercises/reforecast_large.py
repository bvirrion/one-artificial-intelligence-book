import numpy as np
from lab.runplan import finish_time
from sheets import large

base = large()
seen = 10 * 86400 / (base.mtbf_hours / base.machines * 3600)
print(f"expected in the first 10 days: {seen:.1f} failures; observed 104")
for name, p in (("the plan", base), ("failures at the observed rate", large(mtbf_scale=seen / 104)),
                ("and 390 TFLOP/s", large(mtbf_scale=seen / 104, tflops=390.0))):
    days = finish_time(p, n=2000) / 86400
    print(f"{name:32s} P50 {np.median(days):6.2f}  P90 {np.quantile(days, 0.9):6.2f} days")
