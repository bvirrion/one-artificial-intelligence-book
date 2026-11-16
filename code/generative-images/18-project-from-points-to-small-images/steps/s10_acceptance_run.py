import sys

from s01_acceptance import measure, reference, verdict
from s03_points import points
from s04_images import T, images
from s05_planted import SCHEDULES, rescaled, with_terminal_snr
from s06_symptom import unit
from s08_fix import fixed
from s09_flow import flow


def mutant():
    """The fixed recipe, its schedule stretched to keep a terminal SNR of 0.01."""
    return images("mutant", __file__, with_terminal_snr(rescaled(T), 0.01))


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    mutant()
elif __name__ == "__main__":
    ref, ring = reference(), points()[1]["samples"]
    snr = {name: s.snr()[-1] for name, s in SCHEDULES.items()}
    runs = {"copied": (snr["copied, used at 100"], images()),
            "rescaled": (snr["rescaled to 100"], fixed()),
            "flow": (0.0, flow()),  # the straight path ends at pure noise
            "mutant, SNR 0.01": (snr["rescaled, terminal SNR 0.01"], mutant())}
    for name, (terminal, (_, saved)) in runs.items():
        line, passed = verdict(measure(terminal, ring, unit(saved), ref))
        print(f"{name}: {'ACCEPT' if passed else 'REJECT'}\n  {line}")
