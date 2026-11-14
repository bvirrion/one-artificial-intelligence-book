"""Ch. 16's runs of the suite, cached, since several steps, the figures and the tests read
the same ones."""
import hashlib
import inspect
import json
from pathlib import Path

import agents
import suite
from agents import AGENTS
from lab.agentsuite import VERSION, AgentResults, run_suite
from lab.harness import cache_dir


def results(name, trials=5, twins=False):
    """AgentResults of one agent on the suite, cached under a key of everything that made it:
    the agent and suite code, the task files and the settings."""
    h = hashlib.sha256(json.dumps([name, trials, twins, VERSION]).encode())
    for src in (inspect.getsource(agents), inspect.getsource(suite)):
        h.update(src.encode())
    for p in sorted(suite.ROOT.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(suite.ROOT)).encode() + p.read_bytes())
    path = Path(cache_dir()) / "ev16" / f"{name.replace(' ', '-')}-{h.hexdigest()[:12]}.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        run_suite(suite.load(twins=twins), AGENTS[name], trials=trials).to_jsonl(path)
    return AgentResults.from_jsonl(path)
