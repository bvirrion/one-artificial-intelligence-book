"""The checklist of this chapter, read from this machine: each setting, its value here, and
what a training node wants. The process's own cgroup limit is that of whatever started it."""
import os
import re
import shutil
from pathlib import Path


def read(path):
    return Path(path).read_text(encoding="ascii").strip()


def meminfo(key):
    return int(re.search(rf"^{key}:\s+(\d+) kB", read("/proc/meminfo"), flags=re.M)[1])


def settings():
    """(setting, value here, what a training node wants), read from this machine."""
    cgroup = read("/proc/self/cgroup").split("::")[-1]
    limit = Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "memory.max"
    siblings = read("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list")
    nodes = [p.name for p in Path("/sys/devices/system/node").glob("node[0-9]*")]
    mode = re.search(r"\[(\w+)\]", read("/sys/kernel/mm/transparent_hugepage/enabled"))[1]
    return [
        ("base page", f"{os.sysconf('SC_PAGE_SIZE')} bytes",
         "4096, and huge pages where they pay"),
        ("huge-page mode", mode, "madvise, advised before first touch"),
        ("CPUs; cpu0's core is CPUs", f"{os.cpu_count()}; {siblings}",
         "one worker per core, pinned"),
        ("NUMA nodes", f"{len(nodes)}", "loader, memory and GPU on one node"),
        ("swap", f"{meminfo('SwapTotal') // 1024} MiB", "none, or small"),
        ("memory limit", read(limit) if limit.exists() else "none set", "set, with headroom"),
        ("nvidia-smi", "found" if shutil.which("nvidia-smi") else "absent",
         "persistence on, ECC on"),
    ]


if __name__ == "__main__":
    for what, value, want in settings():
        print(f"{what:29s} {value:11s} wants: {want}")
