import math

from lab.diffusion import cosine_schedule
from s02_closed_form import ALPHA_BAR

SCHEDULES = {"linear": ALPHA_BAR, "cosine": cosine_schedule(1000).alpha_bar}


def snr(alpha_bar):
    """Signal-to-noise ratio of x_k: alpha_bar / (1 - alpha_bar), for k = 1..T."""
    return alpha_bar[1:] / (1 - alpha_bar[1:])


if __name__ == "__main__":
    for name, ab in SCHEDULES.items():
        log_snr = snr(ab).log()
        at = " ".join(f"{log_snr[k - 1]:+6.2f}" for k in (1, 100, 250, 500, 750, 1000))
        half = int((ab[1:] < 0.5).nonzero()[0]) + 1
        low = float((log_snr < math.log(0.01)).double().mean())
        print(f"{name:6s}: log SNR at steps 1, 100, 250, 500, 750, 1000:{at}")
        print(f"        SNR below 1 from step {half}; share of steps below 0.01: {low:.3f}")
