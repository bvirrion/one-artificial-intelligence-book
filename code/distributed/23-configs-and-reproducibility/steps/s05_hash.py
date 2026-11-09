"""A new file: one hash per config, whatever the order of the keys or the spelling of the numbers; a hash of the text
as written is not one."""
import hashlib
import json

from lab.checkpoint import config_hash as book6_hash
from lab.configs import config_hash, load_config
from tiny import TrainConfig

a = load_config(TrainConfig, {"lr": 0.01, "seed": 2})
b = load_config(TrainConfig, {"seed": 2, "lr": 1e-2})
c = load_config(TrainConfig, {"seed": 2, "lr": 0.011})
print("same config, other key order and spelling:", config_hash(a), config_hash(b))
print("one value changed:                         ", config_hash(c))


def text_hash(d):
    return hashlib.sha256(json.dumps(d).encode()).hexdigest()[:12]


first, second = {"lr": 0.01, "seed": 2}, {"seed": 2, "lr": 0.01}
print("hash of the JSON as written:", text_hash(first), text_hash(second))
nested_a = {"model": {"d": 32, "block": 32}, "lr": 0.01}
nested_b = {"lr": 0.01, "model": {"block": 32, "d": 32}}
print("Book 6's config_hash, flat:  ", book6_hash(first), book6_hash(second))
print("Book 6's config_hash, nested:", book6_hash(nested_a), book6_hash(nested_b))
print("lab.configs, nested:         ", config_hash(nested_a), config_hash(nested_b))
