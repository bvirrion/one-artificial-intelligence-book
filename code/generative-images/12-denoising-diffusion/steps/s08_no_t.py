import torch
from s06_train import loss_by_step, trained
from s07_sample import report, sample

if __name__ == "__main__":
    for name, model in (("told the step", trained()), ("not told", trained(use_t=False))):
        x, _ = sample(model, 4000, torch.Generator().manual_seed(1))
        h = model.history
        print(f"{name}: final loss {sum(h[-500:]) / 500:.3f}; by band of steps",
              " ".join(f"{v:.3f}" for v in loss_by_step(model)))
        print(f"  samples: {report(x)}")
        print(f"  mean radius {x.norm(dim=1).mean():.3f}")
