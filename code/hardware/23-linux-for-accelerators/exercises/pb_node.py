"""The weekend problem: the node checklist in numbers. The measured gain of huge pages at
512 MiB (s04) and the cost of pinning onto a busy CPU (s09), read from their captured outputs,
and the published remote-memory latency applied to a data loader that waits on 5 million reads
a step on a two-socket Xeon Gold 6248 node, its buffers touched first on the wrong socket.
Counted."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
s04 = (HERE / "outputs/s04_huge.txt").read_text(encoding="utf8")
s09 = (HERE / "outputs/s09_unpinned.txt").read_text(encoding="utf8")
row = re.search(r"^ +512 MiB +([\d.]+) +([\d.]+) +([\d.]+) \[([\d.]+), ([\d.]+)\]", s04,
                flags=re.M)
small, huge, gain, lo, hi = row.groups()
print(f"huge pages, 512 MiB of random reads: {small} -> {huge} ns, {gain} times [{lo}, {hi}]")
ms = {k: float(v) for k, v in re.findall(r"^(.+?) +([\d.]+) ms \[", s09, flags=re.M)}
quiet, busy = (ms[f"{k}, pinned"] / ms[f"{k}, free"] for k in ("quiet", "CPU 4 busy"))
print(f"pinned over free: {quiet:.2f} on a quiet machine, {busy:.2f} pinned onto a busy CPU")
READS, LOCAL, REMOTE = 5e6, 80e-9, 138e-9                    # Velten et al. 2022, idle latency
for where, ns in (("local", LOCAL), ("remote", REMOTE)):
    print(f"loader, memory {where}: {READS * ns * 1e3:.0f} ms a step if every read waits")
print(f"the wrong socket costs {READS * (REMOTE - LOCAL) * 1e3:.0f} ms a step, "
      f"{REMOTE / LOCAL:.2f} times")
