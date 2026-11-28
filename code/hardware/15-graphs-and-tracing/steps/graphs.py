"""What chapter 15's steps share: BASE's first block, untrained and seeded, and dynamo's log
messages kept in a list instead of printed with paths, process ids and times."""
import logging

import torch
import torch._dynamo as dynamo
from lab.base_model import BASE
from lab.gpt import Block

torch.set_num_threads(1)
dynamo.config.automatic_dynamic_local_pgo = False     # no shape profile kept on disk
WARNINGS = []                                         # each message dynamo logs, in full


class Keep(logging.Handler):
    def emit(self, record):
        WARNINGS.append(record.getMessage())


def keep_logs():
    """Send dynamo's messages to WARNINGS, not to torch's handler (again after set_logs)."""
    logger = logging.getLogger("torch._dynamo")
    logger.handlers = [Keep()]
    logger.propagate = False


def block(seed=0):
    torch.manual_seed(seed)
    return Block(BASE).eval()


keep_logs()
