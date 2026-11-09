"""Taking PPO apart on Pendulum: the return of the mean action at the end, five seeds, median and range."""
import numpy as np
from common import OUT, pendulum_run, write_rows

REMOVALS = {
    "nothing": ("", "", ""),
    "observation norm.": ("step", "norm.update(obs)\n        x = norm(obs)", "x = norm(obs)"),
    "reward scale": ("step", "SCALE = 1 - GAMMA", "SCALE = 1.0"),
    "orthogonal init": ("step", "nn.init.orthogonal_(linear.weight, gain)", "gain  # PyTorch's default weights"),
    "lr annealing": ("step", "LR * (1 - i / rollouts)", "LR"),
    "advantage norm.": ("lab", "normalise_advantages: bool = True", "normalise_advantages: bool = False"),
    "clipping": ("lab", "clip: float = 0.2", "clip: float = 1e9"),
    "entropy bonus": ("lab", "entropy_coef: float = 0.01", "entropy_coef: float = 0.0"),
    "gradient clip": ("lab", "max_grad_norm: float = 0.5", "max_grad_norm: float = 1e9"),
    "minibatches": ("step", "minibatches=32", "minibatches=1"),
    "epochs": ("step", "epochs=10,", "epochs=1,"),
}
rows = []
for k, (name, change) in enumerate(REMOVALS.items()):
    final = [run["return"] for run in pendulum_run(change)]
    rows.append([k, name, np.median(final), min(final), max(final)])
write_rows(OUT / "pendulum.csv", ["y", "removed", "median", "lowest", "highest"], rows)
