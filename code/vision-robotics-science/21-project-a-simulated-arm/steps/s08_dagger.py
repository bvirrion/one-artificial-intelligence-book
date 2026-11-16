"""DAgger with the controller as the expert: the policy drives 100 new starts, the
controller labels every decision it visits, and the policy is retrained on everything."""
import acceptance
import policy

base = acceptance.result({"shift": 0.0, "dagger": 0}, mass=1.3)
for rounds in (0, 1, 2):
    settings = {"shift": 0.0, "dagger": rounds}
    rows = policy.trained(dagger=rounds).report["rows"]
    nominal, heavy = acceptance.result(settings), acceptance.result(settings, mass=1.3)
    lo, hi = acceptance.paired(heavy.success, base.success)
    name = f"{rounds} round" + ("" if rounds == 1 else "s")
    print(f"{name}, {rows:6,} rows: nominal {nominal.success.sum():3d}, heavier "
          f"block {heavy.success.sum():3d}; gain on it {lo:+.0%} to {hi:+.0%}, paired")
