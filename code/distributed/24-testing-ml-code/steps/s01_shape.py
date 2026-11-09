"""A new file: the test most suites start with. It checks the shape of the output, and passes on a model whose
attention has no causal mask."""
import torch
from kit import CFG, MUTANTS, mutate
from lab import gpt


def test_shape(model_module, train=None):
    torch.manual_seed(0)
    model = model_module.GPT(CFG)
    ids = torch.randint(CFG.vocab_size, (2, CFG.block_size))
    assert model(ids).shape == (2, CFG.block_size, CFG.vocab_size)


if __name__ == "__main__":
    test_shape(gpt)
    print("shape test on the model: passed")
    name, module, old, new = MUTANTS[0]
    test_shape(mutate(module, old, new))
    print(f"shape test on the model with {name}: passed")
