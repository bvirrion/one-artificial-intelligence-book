"""What the chapter's code does, with no cached model: the detector's shapes and its indifference
to gain, labelled sets, band removal, and the consent checks."""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import detect  # noqa: E402
from consent import ConsentRecord, VoiceService  # noqa: E402
from s03_what_it_sees import without  # noqa: E402


def test_detector_reads_a_crop_and_ignores_gain():
    torch.manual_seed(0)
    model = detect.Detector().eval()
    wave = torch.randn(3, detect.SAMPLES) * 0.1
    with torch.no_grad():
        a, b = model(wave), model(4 * wave)
    assert a.shape == (3,)
    assert torch.allclose(a, b, atol=1e-3)  # a gain is a constant in log-mel, removed by the mean


def test_labelled_puts_real_first():
    sets = [{"real": torch.zeros(2, 5), "fake": torch.ones(3, 5)}]
    x, y = detect.labelled(sets)
    assert x.shape == (5, 5) and y.tolist() == [0, 0, 1, 1, 1]


def test_band_removal_removes_only_that_band():
    t = np.arange(16000) / 16000
    w = np.sin(2 * np.pi * 300 * t) + np.sin(2 * np.pi * 3000 * t)
    left = without(0, 500)(w)
    assert np.allclose(left, np.sin(2 * np.pi * 3000 * t), atol=1e-6)


def test_consent_record_uses_dates_and_revocation():
    r = ConsentRecord("S1", "owner", ("audiobook",), until=date(2027, 1, 1))
    assert r.allows("audiobook", date(2026, 6, 1)) and not r.allows("advert", date(2026, 6, 1))
    assert not r.allows("audiobook", date(2027, 1, 2))
    r.revoked = date(2026, 7, 1)
    assert r.allows("audiobook", date(2026, 6, 30)) and not r.allows("audiobook", date(2026, 7, 1))


def test_service_checks_at_every_synthesis_only_when_asked():
    for each_time, expected in ((True, "refused"), (False, "made")):
        record = ConsentRecord("S1", "owner", ("assistant",), until=date(2027, 1, 1))
        service = VoiceService({"S1": record}, check_each_time=each_time)
        assert service.enrol("S1", "assistant", date(2026, 1, 1)) == "enrolled S1"
        service.revoke("S1", date(2026, 2, 1))
        assert service.say("S1", "assistant", date(2026, 3, 1)).startswith(expected)
        assert "S1" in service.cache
    assert VoiceService({}).enrol("S3", "assistant", date(2026, 1, 1)).startswith("refused")
