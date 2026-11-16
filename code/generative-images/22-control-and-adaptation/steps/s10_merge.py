import torch
from lab.lora import merge_lora, set_adapter, unmerge_lora
from s01_layout import MAP_CHANNELS  # noqa: F401  (puts chapter 21 on the path)
from s04_train import trained  # chapter 21
from s07_teal import context
from s08_drift import ASK, OTHERS, fine_tune

if __name__ == "__main__":
    base, model = trained(), fine_tune()
    g = torch.Generator().manual_seed(0)
    x, t = torch.randn(32, 3, 32, 32, generator=g), torch.rand(32, generator=g)
    with torch.no_grad():
        teal, others = context(ASK), context(OTHERS)
        adapted, before = model(x, t, teal), base(x, t, others)
        merge_lora(model)
        print(f"merged, against adapter on: {(model(x, t, teal) - adapted).abs().max():.1e}")
        unmerge_lora(model)
        set_adapter(model, False)
        print(f"adapter off, against base : {(model(x, t, others) - before).abs().max():.1e}")
        set_adapter(model, True)
        print(f"adapter on, against base  : {(model(x, t, others) - before).abs().max():.1e}")
