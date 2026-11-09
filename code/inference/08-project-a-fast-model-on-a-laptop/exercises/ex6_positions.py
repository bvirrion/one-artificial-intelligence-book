"""Exercise 8.6: compile ex6_positions.cpp against lab/engine/forward.hpp and run it on BASE."""
import subprocess
from pathlib import Path

from common import FAST, build
from lab.export import engine_dir

exe = build((Path(__file__).parent / "ex6_positions.cpp").read_text(encoding="utf8"), FAST, "ex6")
print(subprocess.run([str(exe), str(engine_dir() / "base.oaiw")], capture_output=True, text=True, check=True).stdout,
      end="")
