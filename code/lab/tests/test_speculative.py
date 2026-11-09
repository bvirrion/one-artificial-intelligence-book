import pytest
import torch
from lab.gpt import GPT, GPTConfig
from lab.kv import generate_cached
from lab.speculative import NgramDraft, PromptLookup, probabilities, speculative_generate, verify


def models(draft_block=64):
    torch.manual_seed(0)
    target = GPT(GPTConfig(528, 32, 2, 2, 64)).eval()
    draft = GPT(GPTConfig(528, 16, 2, 1, draft_block)).eval()
    return target, draft


@pytest.mark.parametrize("k", [0, 1, 3, 5])
def test_greedy_speculation_is_greedy_decoding(k):
    target, draft = models()
    ids = torch.randint(512, (1, 10), generator=torch.Generator().manual_seed(k))
    out, stats = speculative_generate(target, draft, ids, 40, k, temperature=0)
    assert torch.equal(out, generate_cached(target, ids, 40, temperature=0))
    assert stats.tokens == 40 and stats.proposed <= k * stats.target_calls


def test_a_draft_with_a_shorter_block_is_cropped():
    target, draft = models(draft_block=16)
    ids = torch.randint(512, (1, 20), generator=torch.Generator().manual_seed(1))
    out, _ = speculative_generate(target, draft, ids, 40, 4, temperature=0)
    assert torch.equal(out, generate_cached(target, ids, 40, temperature=0))


def test_verification_keeps_the_target_distribution():
    g = torch.Generator().manual_seed(3)
    p = probabilities(torch.randn(2, 528, generator=g) * 2, 1.0)
    q = probabilities(torch.randn(1, 528, generator=g) * 2, 1.0)
    counts = torch.zeros(528)
    for _ in range(20_000):
        d = torch.multinomial(q[0], 1, generator=g).item()
        m, token = verify(p, q, [d], g)
        counts[d if m else token] += 1
    # total variation: sampling noise alone gives about 0.04 over 528 ids; the draft itself is 0.86 away
    assert 0.5 * (counts / counts.sum() - p[0]).abs().sum() < 0.06 < 0.5 * (q[0] - p[0]).abs().sum()


def test_sampled_output_never_has_banned_ids_and_has_n_tokens():
    target, draft = models()
    out, stats = speculative_generate(target, draft, torch.zeros(1, 5, dtype=torch.long), 50, 4, temperature=1.0)
    assert out.shape == (1, 55) and out.max() < 512 and stats.tokens == 50


def test_ngram_draft_backs_off_and_prompt_lookup_copies():
    draft = NgramDraft([1, 2, 3, 1, 2, 3, 1, 2, 4, 7, 7, 7], 3)
    assert draft.next_token([9, 1, 2]) == 3 and draft.next_token([9, 4]) == 7 and draft.next_token([300]) is None
    tokens, probs = draft.propose(torch.tensor([[5, 1, 2]]), 4, 0, None)
    assert tokens == [3, 1, 2, 3] and probs.shape == (4, 528)
    tokens, _ = PromptLookup(3).propose(torch.tensor([[8, 4, 5, 6, 9, 4, 5]]), 3, 0, None)
    assert tokens == [6, 9, 4]


def test_cheap_drafts_keep_greedy_output():
    target, _ = models()
    ids = torch.randint(512, (1, 12), generator=torch.Generator().manual_seed(2))
    reference = generate_cached(target, ids, 30, temperature=0)
    for draft in (NgramDraft(torch.randint(512, (2000,)), 3), PromptLookup(3)):
        assert torch.equal(speculative_generate(target, draft, ids, 30, 4, temperature=0)[0], reference)
