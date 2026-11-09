"""A tied model: how many keys, how many parameters?"""
from lab.micro import Linear, Module


class Tied(Module):
    def __init__(self):
        super().__init__()
        self.encode = Linear(4, 4)
        self.decode = Linear(4, 4)
        self.decode.weight = self.encode.weight


model = Tied()
print("keys", list(model.state_dict()))
print("named parameters", [name for name, _ in model.named_parameters()])
print("numbers", model.num_parameters())
