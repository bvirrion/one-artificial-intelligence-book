"""Finds nvcc (on PATH or in the toolkit's default place) and reads ptxas's resource lines."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

NVCC = shutil.which("nvcc") or next((p for p in ["/usr/local/cuda/bin/nvcc"] if Path(p).exists()),
                                    None)


def resources(source, *flags):
    """{kernel: {"registers", "spill_stores", "smem"}} from nvcc --resource-usage."""
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([NVCC, "-arch=sm_80", "-O2", "--resource-usage", *flags, "-c", "-o",
                              f"{tmp}/k.o", str(source)], capture_output=True, text=True,
                             check=True).stderr
    found, name = {}, None
    for line in out.splitlines():
        if m := re.search(r"Function properties for (\S+)", line):
            name = m.group(1)
        elif m := re.search(r"(\d+) bytes spill stores", line):
            found.setdefault(name, {})["spill_stores"] = int(m.group(1))
        elif m := re.search(r"Used (\d+) registers", line):
            smem = re.search(r"(\d+) bytes smem", line)
            found[name].update(registers=int(m.group(1)), smem=int(smem.group(1)) if smem else 0)
    return found
