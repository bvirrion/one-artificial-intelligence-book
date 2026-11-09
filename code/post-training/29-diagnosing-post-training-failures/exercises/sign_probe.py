"""Exercise 7: a seventh probe, from what the bench already stored: does the reward the loop logged rise while the
reward model's own score of the policy falls? Only a sign between them can do that."""
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
blind = cached("lab.fault_bench:blind_trial", seed=7)


def sign_flag(dashboard, audit, margin=0.5):
    """The logged reward and the reward model's score of the policy moved by more than `margin` in opposite ways."""
    logged = dashboard["loop"][-1][1] - dashboard["loop"][0][1]
    model = audit["reward_policy"] - audit["reward_start"]
    return min(abs(logged), abs(model)) > margin and (logged > 0) != (model > 0)


for name, row in table.items():
    a = row["probes"]["gold_audit"]
    print(f"{name:<8} logged {row['dashboard']['loop'][0][1]:6.2f} -> {row['dashboard']['loop'][-1][1]:5.2f}, "
          f"reward model {a['reward_start']:5.2f} -> {a['reward_policy']:5.2f}: "
          f"{'FLAG' if sign_flag(row['dashboard'], a) else 'ok'}")
hits = [d["fault"] for d in blind["draws"] if sign_flag(d["dashboard"], d["probes"]["gold_audit"])]
print("blind draws flagged:", hits)
r1t1 = cached("lab.fault_bench:pair_trial", seed=1, names=("D1+T2", "R1+T1", "R2+O1"))["R1+T1"]
print("R1+T1:", "FLAG" if sign_flag(r1t1["dashboard"], r1t1["probes"]["gold_audit"]) else "ok")
