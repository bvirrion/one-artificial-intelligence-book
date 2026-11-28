"""Decoding a 6.7-billion-parameter model in bfloat16, as lab.perfmodel operators: one new
token for each sequence of a batch reads every weight once and each sequence's KV cache once."""
from inputs import MEMORY_GB, PRICE_HOUR, part
from lab.accounting import parameters
from lab.gpt import GPTConfig
from lab.perfmodel import Op

cfg = GPTConfig(32000, 4096, 32, 32, 2048)
P = parameters(cfg)["total"]


def decode(batch, context, w=2):
    """The step's operators, and the bytes the weights and the batch's caches occupy."""
    kv = 2 * w * cfg.layers * context * cfg.d  # keys and values of one sequence
    ops = [Op("weights", 2 * P * batch, w * P),
           Op("KV cache", 4 * cfg.layers * context * cfg.d * batch, kv * batch)]
    return ops, w * P + kv * batch


def per_million(name, batch, context):
    """Dollars per million output tokens at the part's rental price; None if it does not fit."""
    ops, nbytes = decode(batch, context)
    if nbytes > MEMORY_GB[name] * 1e9:
        return None
    return PRICE_HOUR[name] / 3600 * part(name).compute_time(ops) / batch * 1e6
