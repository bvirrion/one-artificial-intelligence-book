from lab.env_kit import AddEnv
from lab.sft import cached
from s01_acceptance import THREE, accept, record
from s05_loop import spread

runs = [cached("lab.reasoner:project", seed=s, **THREE)["points"] for s in (1, 2, 3)]
print("3 digits, 2,000 SFT steps, 200 updates; lowest, median, highest of 3 seeds")
for u in (0, 50, 100, 200):
    at = [run[u // 10] for run in runs]
    print(f"   update {u:3d}: sampled {spread(p['sampled'] for p in at)},"
          f" greedy {spread(p['greedy'] for p in at)},"
          f" worked share {spread(p['share'] for p in at)}")
right, plain = (cached("lab.reasoner:project", seed=1, **kw)
                for kw in ({"resume": "right"}, {}))
print("the resumed run measures as the unbroken one:", right["points"] == plain["points"])
print("the project, seed 1")
accept(record(right, cached("lab.reasoner:project", seed=1, **THREE), AddEnv(2), right))
