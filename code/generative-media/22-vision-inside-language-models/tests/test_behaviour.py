"""What the chapter's code does, with no cached model: the image slots in the template, the loss
mask, the pooling of patch vectors, and both fusions on a small untrained GPT."""
import torch
from lab import vlm
from lab.chat import SPECIALS, load_tokenizer
from lab.gpt import GPT, GPTConfig


def small_gpt():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=528, d=32, heads=2, layers=2, block_size=64))


def test_slots_follow_the_user_token_and_the_mask_covers_the_reply():
    tok = load_tokenizer()
    ids, mask = vlm.vlm_prompt(tok, "what colour is the disc?", "red")
    assert ids[:2] == [SPECIALS["begin"], SPECIALS["user"]]
    assert ids[2:2 + vlm.N_IMAGE] == [vlm.IMAGE] * vlm.N_IMAGE
    assert vlm.IMAGE not in ids[2 + vlm.N_IMAGE:]
    targets = [ids[p + 1] for p, m in enumerate(mask) if m]
    assert targets == tok.encode("red") + [SPECIALS["end"]]
    plain, _ = vlm.vlm_prompt(tok, "what colour is the disc?", "red", slots=False)
    assert plain == ids[:2] + ids[2 + vlm.N_IMAGE:]


def test_batch_trains_only_the_replies():
    tok = load_tokenizer()
    ids, target = vlm.batch(tok, [("how many objects are there?", "two"), ("hi?", "one")])
    assert ids.shape == target.shape
    for r, reply in enumerate(("two", "one")):
        assert target[r][target[r] >= 0].tolist() == tok.encode(reply) + [SPECIALS["end"]]


def test_pooling_averages_two_by_two_patches():
    patches = torch.arange(64.0).repeat(3, 1).T[None]  # patch k holds k, on an 8 x 8 grid
    pooled = vlm.image_tokens(patches)
    assert pooled.shape == (1, 16, 3)
    assert float(pooled[0, 0, 0]) == (0 + 1 + 8 + 9) / 4
    assert float(pooled[0, 15, 0]) == (54 + 55 + 62 + 63) / 4


def test_image_changes_the_tokens_model_but_not_a_closed_cross_gate():
    tok = load_tokenizer()
    features = torch.randn(2, 16, 32)
    ids, _ = vlm.batch(tok, [("what colour is the disc?", "red")] * 2)
    model = vlm.VLM(small_gpt()).eval()
    with torch.no_grad():
        a, b = model(ids, features), model(ids, torch.zeros_like(features))
    assert a.shape == (2, ids.shape[1], 528)
    assert not torch.allclose(a[:, -1], b[:, -1])
    text, _ = vlm.batch(tok, [("what colour is the disc?", "red")] * 2, slots=False)
    cross = vlm.VLM(small_gpt(), fusion="cross").eval()
    with torch.no_grad():  # every gate starts at 0, so the image cannot matter yet
        assert torch.allclose(cross(text, features), cross(text, torch.zeros_like(features)))
        assert torch.allclose(cross(text, features), cross.gpt(text))
