import torch
from iv_dpo import dpo_loss
from iv_seq_logprob import sequence_logprob


def dpo_step(policy, ref, opt, batch, beta=0.1):
    """One DPO step. batch: chosen ids, chosen answer mask, rejected ids, rejected
    answer mask, each (B, T). The reference is frozen and runs without a graph."""
    c, mc, r, mr = batch
    pol_c = sequence_logprob(policy(c), c, mc)
    pol_r = sequence_logprob(policy(r), r, mr)
    with torch.no_grad():
        ref_c = sequence_logprob(ref(c), c, mc)
        ref_r = sequence_logprob(ref(r), r, mr)
    loss, margin = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item(), margin.mean().item()
