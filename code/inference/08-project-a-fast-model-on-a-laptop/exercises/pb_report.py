"""Weekend problem of chapter 8: the laptop report. Each configuration timed in five separate processes (best of
five runs inside each), with its memory: the weights, the KV cache, and the peak resident size of the process."""
import os
import statistics
import subprocess
import sys

from common import CHAPTER, FAST, SOURCE, build
from lab.export import engine_dir

TORCH = """
import resource, time, torch
from lab.base_model import base_model
from lab.kv import generate_cached
torch.set_num_threads(1)
model, _ = base_model()
prompt, best = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]]), 1e9
for _ in range(5):
    start = time.perf_counter()
    generate_cached(model, prompt, 120, temperature=0)
    best = min(best, time.perf_counter() - start)
print(1000 * best / 120, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
"""


def child(command):
    """ms per token from the command's output, and the peak resident size of that one process in MB, as GNU time
    reports it (a process forked from this one would count this one's memory too)."""
    done = subprocess.run(["/usr/bin/time", "-f", "%M", *command], capture_output=True, text=True, check=True,
                          cwd=CHAPTER, env={**os.environ, "OAI_TIME": "1"})
    out = done.stdout.split()
    return float(out[-4] if out[-1] == "token" else out[0]), int(done.stderr.split()[-1]) / 1024


weights = str(engine_dir() / "base.oaiw")
rust = engine_dir() / "pb_forward_rs"
subprocess.run(["rustc", "--edition", "2021", "-O", "-o", str(rust), "steps/s11_forward.rs"], check=True, cwd=CHAPTER)
configs = {"PyTorch, KV cache": [sys.executable, "-c", TORCH],
           "C++ -O2": [str(build(SOURCE, ["-O2"], "pb_o2")), weights],
           "C++ -O3 -march -ffast-math": [str(build(SOURCE, FAST, "pb_fast")), weights],
           "Rust -O": [str(rust)]}
print("configuration                 five processes, ms per token          median  spread   peak MB")
for name, command in configs.items():
    runs = [child(command) for _ in range(5)]
    times = sorted(t for t, _ in runs)
    spread = (times[-1] - times[0]) / statistics.median(times)
    print(f"{name:28} {' '.join(f'{t:6.4f}' for t in times)}  {statistics.median(times):6.4f}  {spread:5.0%}  "
          f"{max(r for _, r in runs):8.1f}")
d, layers, block = 128, 4, 128
print(f"weights {os.path.getsize(weights):,} bytes; KV cache {2 * layers * block * d * 4:,} bytes at the full block")
