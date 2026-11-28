import torch.nn.functional as F


def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1):
    """DPO from summed sequence log-probabilities of the chosen (c) and rejected (r)
    answers under the policy and the frozen reference. Returns the loss and the
    implicit reward margin of each pair."""
    margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    return -F.logsigmoid(margin).mean(), margin.detach()
