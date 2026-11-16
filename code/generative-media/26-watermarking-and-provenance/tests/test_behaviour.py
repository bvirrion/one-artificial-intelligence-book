"""What the chapter's code does, with no cached model: the green lists, the z-score's null
distribution, the audio and image marks on random signals, and the manifest's verdicts."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import mark  # noqa: E402
import media  # noqa: E402
import provenance  # noqa: E402

TABLE = mark.green_table()


def test_green_lists_are_half_and_fixed_by_the_key():
    assert (TABLE.sum(1) == 264).all()
    assert torch.equal(TABLE, mark.green_table())
    assert not torch.equal(TABLE, mark.green_table(key=27))


def test_z_score_is_standard_normal_on_random_tokens():
    text = torch.randint(528, (2000, 101), generator=torch.Generator().manual_seed(0))
    z = mark.z_score(text, TABLE)
    assert abs(float(z.mean())) < 0.1 and abs(float(z.std()) - 1) < 0.1


def test_all_green_text_scores_sqrt_t():
    ids = [0]
    for _ in range(100):
        ids.append(int(TABLE[ids[-1]].nonzero()[0]))
    assert abs(float(mark.z_score(torch.tensor([ids]), TABLE)) - 10.0) < 1e-5


def test_audio_mark_on_noise():
    rng = np.random.default_rng(0)
    plain = rng.normal(0, 0.1, 64_000)
    assert abs(media.detect_audio(plain)) < 4
    assert media.detect_audio(media.mark_audio(plain)) > 4
    assert abs(media.detect_audio(media.mark_audio(plain), key=99)) < 4


def test_image_mark_on_a_flat_image():
    flat = np.full((3, 64, 64), 0.5)
    assert media.detect_image(media.mark_image(flat)) > 20
    assert media.detect_image(media.mark_image(flat)[:, 3:51, 7:55]) > 20


def test_manifest_verdicts():
    data, key = b"some bytes", b"k"
    m = provenance.sign(data, {"generator": "x"}, key)
    assert provenance.verify(data, m, key).startswith("valid")
    assert "not the one" in provenance.verify(data + b"!", m, key)
    assert "invalid" in provenance.verify(data, m | {"claims": {"generator": "y"}}, key)
    assert "invalid" in provenance.verify(data, m, b"other")
    assert "nothing" in provenance.verify(data, None, key)
