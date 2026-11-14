"""Exercise 2: a program that waits without computing, under a limit of CPU time and under a
limit of wall time; and a program that writes a large file, under a limit of file size."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sandbox import PYTHON, Sandbox  # noqa: E402
from workspace import WS, make  # noqa: E402

make()
(WS / "wait.py").write_text("import time\ntime.sleep(4)\nprint('done waiting')\n")
(WS / "big.py").write_text("with open('big.bin', 'wb') as f:\n"
                           "    for _ in range(64):\n        f.write(bytes(2 ** 20))\n")
for cpu_s, timeout_s in ((1, 10), (10, 2)):
    r = Sandbox(WS, cpu_s=cpu_s, timeout_s=timeout_s, isolate="none").run([PYTHON, "wait.py"])
    end = "timed out" if r.timed_out else f"exit {r.code}, {r.stdout.strip()}"
    print(f"wait.py, {cpu_s:2} s of CPU, {timeout_s:2} s of wall time: {end} "
          f"after {r.seconds:.0f} s")
r = Sandbox(WS, file_mb=8, isolate="none").run([PYTHON, "big.py"])
size = (WS / "big.bin").stat().st_size // 2 ** 20
print(f"big.py, files of 8 MB at most: exit {r.code}, the file stopped at {size} MB")
print("  " + r.stderr.strip().splitlines()[-1])
