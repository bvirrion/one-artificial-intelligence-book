from s06_ring import SETUPS, run

if __name__ == "__main__":
    act, width, _ = SETUPS["ReLU, generator 10x slower"]
    for g_lr, d_steps in ((1e-4, 1), (1e-4, 5), (1e-3, 1), (1e-3, 5)):
        history = run(act, width, g_lr, steps=6000, d_steps=d_steps, every=1500)[1]
        modes = " ".join(f"{len(m)}" for _, m, _, _ in history)
        print(f"ReLU, generator rate {g_lr:.0e}, {d_steps} D steps per G step:"
              f" modes covered every 1,500 steps {modes}")
