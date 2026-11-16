"""The arm of chapter 12 meets the block: lab/arm_contact.py's push scene, the one chapters
17 to 21 use. The hand waits behind the block for 1 s, strikes it with a target moving right
at 1 m/s for 0.3 s, then pulls back. Where the block ends, in each contact model, with
physics steps of 1 ms and 5 ms inside each 10 ms control period, and with mu 0.2 to 0.4."""
from lab.arm_contact import PushScene, reach_torque


def strike(scene, seconds=3.0):
    scene.reset()
    for k in range(int(round(seconds / scene.dt))):
        t = k * scene.dt
        x = 0.8 + 1.0 * (t - 1.0) if 1.0 <= t < 1.3 else 0.8
        scene.step(reach_torque(scene.arm, scene.q, scene.qd, (x, scene.table_y + 0.05)))
    return scene


if __name__ == "__main__":
    for contact in ("impulse", "penalty"):
        for substeps in (10, 2):
            s = strike(PushScene(contact=contact, substeps=substeps))
            print(f"{contact:>7}, {s.physics_dt * 1000:.0f} ms steps, mu 0.3: block ends at "
                  f"{s.block_x:.3f} m")
    for mu in (0.2, 0.4):
        s = strike(PushScene(mu=mu))
        print(f"impulse, 1 ms steps, mu {mu}: block ends at {s.block_x:.3f} m")
