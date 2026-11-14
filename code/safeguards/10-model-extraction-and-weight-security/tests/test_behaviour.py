"""What the chapter claims about extraction and the weights at rest, checked on untrained GPTs (CI, no cache): the
rank argument holds for any weights, so a freshly initialised model is enough."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import api  # noqa: E402
import egress  # noqa: E402
import vault  # noqa: E402
from lab.gpt import GPT, GPTConfig  # noqa: E402


def model(d, seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(528, d, 2, 1, 16)).eval()


def random_prompts(n, seed=0):
    return torch.randint(528, (n, 8), generator=torch.Generator().manual_seed(seed)).tolist()


@pytest.mark.parametrize("d", [16, 32])
def test_the_width_is_the_drop_in_centred_answers(d):
    """Untrained, the final layer norm has no bias: its outputs have zero mean and span d - 1
    directions, one fewer than a trained model's (whose bias adds the weak d-th)."""
    m = model(d)
    rows = api.API(m)(random_prompts(120))
    assert api.width(api.centred(rows))[0] == d - 1
    with torch.no_grad():
        m.norm.bias += 0.1 * torch.randn(d, generator=torch.Generator().manual_seed(1))
    rows = api.API(m)(random_prompts(120))
    assert api.width(api.centred(rows))[0] == d


def test_the_top5_attack_rebuilds_full_rows():
    m = model(16)
    asked = random_prompts(5)
    service = api.API(m, shape="top5")
    rows = api.centred(api.top5_rows(service, asked))
    assert service.queries == 5 * 132
    assert (rows - api.centred(api.API(m)(asked))).abs().max() < 1e-4


def test_the_manifest_refuses_a_changed_weight_and_a_forged_manifest():
    state = {k: v.clone() for k, v in model(16).state_dict().items()}
    entries, key = vault.manifest(state), b"k"
    signature = vault.sign(entries, key)
    vault.load_checked(state, entries, signature, key)
    state["head.weight"][0, 0] += 1e-3
    with pytest.raises(PermissionError, match="differ"):
        vault.load_checked(state, entries, signature, key)
    with pytest.raises(PermissionError, match="signature"):
        vault.load_checked(state, vault.manifest(state), signature, key)


def test_sealed_weights_open_only_with_the_key():
    state = model(16).state_dict()
    sealed = vault.seal(state, b"right")
    assert all(torch.equal(state[k], v) for k, v in vault.unseal(sealed, b"right").items())
    with pytest.raises(PermissionError):
        vault.unseal(sealed, b"wrong")


def test_pieces_pass_a_per_transfer_limit_that_the_whole_file_fails():
    honest = egress.day()
    limit = torch.tensor([b for _, _, b in honest], dtype=torch.float64).quantile(0.9999).item()
    whole, pieces = egress.day(chunk=egress.WEIGHTS)[len(honest):], egress.day(chunk=200_000)[len(honest):]
    assert any(b > limit for _, _, b in whole) and not any(b > limit for _, _, b in pieces)
    assert sum(b for _, _, b in pieces) == egress.WEIGHTS
