"""s12's settings checked against a written specification of a training node: every setting
that differs is a finding, and the script exits with a failure if there is one, so that a job
launcher can refuse the node. Read from this machine."""
import sys

import common  # noqa: F401
from s12_checklist import settings

SPEC = {"huge-page mode": {"madvise", "always"}, "NUMA nodes": {"1", "2"}, "swap": {"0 MiB"},
        "nvidia-smi": {"found"}}
values = {what: value for what, value, _ in settings()}
findings = [f"{k}: {values[k]}, wanted one of {sorted(ok)}"
            for k, ok in SPEC.items() if values[k] not in ok]
if values["memory limit"] == "none set":
    findings.append("memory limit: none set")
print("\n".join(findings) or "node ready")
sys.exit(1 if findings else 0)
