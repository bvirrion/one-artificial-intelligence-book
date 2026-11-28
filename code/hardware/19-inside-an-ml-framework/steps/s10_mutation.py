"""An operator that scales its input in place to save memory, registered as if it did not
touch its input (mutates_args=()). It returns the right numbers; torch.library.opcheck
tests what the schema promises and finds the lie before a compiler acts on it."""
import torch


@torch.library.custom_op("hw::scale_", mutates_args=())        # should be ("x",)
def scale_(x: torch.Tensor, s: float) -> torch.Tensor:
    x.mul_(s)                                                   # writes into its input
    return x.clone()


@scale_.register_fake
def _(x, s):
    return torch.empty_like(x)


x = torch.arange(4.0)
print(f"result {torch.ops.hw.scale_(x, 2.0).tolist()}; the input is now {x.tolist()}")
report = torch.library.opcheck(torch.ops.hw.scale_.default, (torch.arange(4.0), 2.0),
                               raise_exception=False)
for test, outcome in report.items():
    first = outcome if outcome == "SUCCESS" else str(outcome).splitlines()[0][:58]
    print(f"{test:27s} {first}")
