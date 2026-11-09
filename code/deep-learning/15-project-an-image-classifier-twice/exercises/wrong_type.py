"""What micro accepts: a NumPy float32 batch, a list, a torch tensor turned to NumPy, a torch tensor."""
import numpy as np
import torch
from lab import micro

model = micro.Sequential(micro.Linear(4, 3))
batch = torch.rand(2, 4)
for name, value in (("numpy integers", np.arange(8).reshape(2, 4)), ("list", batch.tolist()),
                    ("torch .numpy()", batch.numpy()), ("torch tensor", batch)):
    try:
        out = model(micro.Tensor(value)) if name != "torch tensor" else model(value)
        print(f"{name:15s} runs, output dtype {out.data.dtype}")
    except TypeError as error:
        print(f"{name:15s} TypeError: {error}")
print(f"wrapped first:  {model(micro.Tensor(batch)).data.dtype}, the same numbers: "
      f"{np.allclose(model(micro.Tensor(batch)).data, model(micro.Tensor(batch.numpy())).data)}")
