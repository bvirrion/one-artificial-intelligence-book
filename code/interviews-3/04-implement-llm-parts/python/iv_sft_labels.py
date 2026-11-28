import numpy as np

IGNORE = -100


def sft_pairs(ids, is_assistant):
    """Inputs and targets for supervised fine-tuning on a chat. Position t predicts
    ids[t + 1], so the target is kept when that NEXT token is the assistant's."""
    ids, is_assistant = np.asarray(ids), np.asarray(is_assistant, dtype=bool)
    inputs, targets = ids[:-1], ids[1:].copy()
    targets[~is_assistant[1:]] = IGNORE
    return inputs, targets
