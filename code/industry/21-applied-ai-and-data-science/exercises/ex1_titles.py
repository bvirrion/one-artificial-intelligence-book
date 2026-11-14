"""Exercise 1: send invented titles through the applied sub-family rule (first match wins)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "derive"))
from derive_applied import sub_family  # noqa: E402

TITLES = ["Forward Deployed Engineer, Public Sector", "Applied AI Engineer, Startups",
          "Solutions Architect, Financial Services", "Data Scientist, Growth",
          "Engineering Manager, Forward Deployed", "Deployment Lead, Japan",
          "AI Success Engineer", "Manager, Applied AI Architecture",
          "Applied Scientist, Customer Models", "Field CTO"]
for t in TITLES:
    print(f"{t:44} {sub_family(t)}")
