"""Exercise 5: the run of the chapter's NaN, with PyTorch's anomaly detection on during each backward pass: the error
it raises at the first backward computation that makes a NaN, and the forward operation it names."""
import warnings

from _step import run

warnings.simplefilter("ignore")  # detect_anomaly warns that it is slow, once per pass
ANOMALY = "            with torch.autograd.detect_anomaly():\n                loss.backward()\n"
ns = run("s05_nan_where.py", replace=[("            loss.backward()\n", ANOMALY)], stop="class FirstNonFinite:")
at = {}


def batch(step, x, y):  # the shard of the chapter, noting the update it serves
    at["update"] = step + 1
    return ns["corrupt_shard"](step, x, y)


try:
    ns["run_broken"]("nan_anomaly", ns["Fault"](batch=batch))
    print("no error: no backward computation made a NaN")
except RuntimeError as error:
    print(f"update {at['update']}: {str(error).splitlines()[0]}")
