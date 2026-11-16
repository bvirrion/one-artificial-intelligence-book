"""Weekend problem: the robustness ratio, success under each change over nominal success,
for the controller, the policy and the policy trained with a randomised camera."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import acceptance  # noqa: E402

CHANGES = {"heavier": ({"mass": 1.3}, {"mass": 1.3}), "friction": ({"mu": 1.5}, {"mu": 1.5}),
           "noise": ({"noise": 0.01}, {"joint_noise": 0.01}),
           "camera": ({"shift": 0.02}, {"shift": 0.02})}
METHODS = {"controller": "controller", "policy": {"shift": 0.0, "dagger": 0},
           "randomised": {"shift": 0.03, "dagger": 0}}
for name, method in METHODS.items():
    base = acceptance.result(method).success.mean()
    row = f"{name:10s} nominal {base:.2f}"
    for change, (to_controller, to_policy) in CHANGES.items():
        kw = to_controller if method == "controller" else to_policy
        row += f"  {change} {acceptance.result(method, **kw).success.mean() / base:.2f}"
    print(row)
