"""Both methods under four changes to the cell: a block 30 % heavier, half as much friction
again, noisy sensors and the camera moved 2 cm; with intervals."""
import acceptance

POLICY = {"shift": 0.0, "dagger": 0}
CHANGES = {"nominal": ({}, {}),
           "block 30 % heavier": ({"mass": 1.3}, {"mass": 1.3}),
           "friction x 1.5": ({"mu": 1.5}, {"mu": 1.5}),
           "sensor noise": ({"noise": 0.01}, {"joint_noise": 0.01}),   # 1 cm; 0.01 rad
           "camera 2 cm right": ({"shift": 0.02}, {"shift": 0.02})}
print(f"{'':19s} {'controller':>21s}  {'policy':>20s}")
for name, (to_controller, to_policy) in CHANGES.items():
    row = f"{name:19s}"
    for r in (acceptance.result("controller", **to_controller),
              acceptance.result(POLICY, **to_policy)):
        lo, hi = acceptance.wilson(r.success.sum(), len(r.success))
        row += f"  {r.success.sum():3d} ({lo:4.0%} to {hi:4.0%})"
    print(row)
