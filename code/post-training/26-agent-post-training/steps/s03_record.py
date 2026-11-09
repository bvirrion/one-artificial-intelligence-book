from collections import Counter

from lab.env_kit import oracle_policy
from lab.runcache import cache_dir
from lab.tool_env import ToolEnv, read_episodes, record_episodes

# 2,000 recorded episodes of the rule, written to a file whose first line is a fingerprint of
# the rest.
env = ToolEnv()
path = cache_dir() / "pst26-episodes.jsonl"
episodes = record_episodes(env, oracle_policy(env), 2000, seed=1, path=path)
kinds = Counter((env.draw(1 + i).family, len(e)) for i, e in enumerate(episodes))
print(f"{len(episodes)} episodes in {path.name}, {path.stat().st_size} bytes")
print("by task and number of messages:",
      ", ".join(f"{k} {m}: {n}" for (k, m), n in sorted(kinds.items())))
print("first line:", path.read_text(encoding="utf8").splitlines()[0])
assert read_episodes(path) == episodes
lines = path.read_text(encoding="utf8").splitlines()
n = next(i for i, line in enumerate(lines) if "calc" in line)
lines[n] = lines[n].replace("calc", "cals", 1)  # one byte changed in one episode
path.with_suffix(".bad").write_text("\n".join(lines) + "\n", encoding="utf8")
try:
    read_episodes(path.with_suffix(".bad"))
except ValueError as err:
    print("a changed file:", err)
path.with_suffix(".bad").unlink()
