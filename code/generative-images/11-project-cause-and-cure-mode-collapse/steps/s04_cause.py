from s03_collapse import cached

KNOBS = {"generator width 16": {"g_width": 16}, "generator width 64": {"g_width": 64},
         "generator width 128": {"g_width": 128}, "5 discriminator steps": {"d_steps": 5},
         "generator rate 1e-4": {"g_lr": 1e-4}}

if __name__ == "__main__":
    runs_by_knob = {**cached("s03_collapse.py", {"small": {}}), **cached(__file__, KNOBS)}
    for name, runs in runs_by_knob.items():
        modes = " ".join(f"{m:2d}" for m, _ in runs)
        quality = " ".join(f"{q:.2f}" for _, q in runs)
        print(f"{name:22s} modes {modes}   quality {quality}")
