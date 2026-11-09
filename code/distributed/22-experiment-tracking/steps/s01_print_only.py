"""A new file: a run that prints. Three runs, two with the same settings, and the comparison made by eye."""
from tiny import train


def show(step, train_loss, select, report):
    print(f"  step {step:3}  train {train_loss:.3f}  val {select:.3f}")


for lr in (3e-3, 3e-3, 1e-2):
    print(f"run with lr = {lr}")
    train({"lr": lr}, show, every=100)
