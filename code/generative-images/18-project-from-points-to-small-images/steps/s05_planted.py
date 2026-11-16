import torch
from lab.diffusion import linear_schedule, schedule_from_alpha_bar
from s04_images import T


def rescaled(T, beta_1=1e-4, beta_T=0.02, built_for=1000):
    """The linear schedule built for `built_for` steps, its betas scaled to T steps."""
    return linear_schedule(T, beta_1 * built_for / T, beta_T * built_for / T)


def with_terminal_snr(schedule, snr):
    """Shift and stretch sqrt(alpha_bar): step 1 kept, step T at the given SNR (0 allowed)."""
    r = schedule.alpha_bar[1:].sqrt()
    end = (snr / (1 + snr)) ** 0.5
    return schedule_from_alpha_bar((end + (r - r[-1]) * (r[0] - end) / (r[0] - r[-1])) ** 2)


SCHEDULES = {"built for 1,000, used at 1,000": linear_schedule(1000),
             "copied, used at 100": linear_schedule(T),
             "rescaled to 100": rescaled(T),
             "rescaled, terminal SNR 0.01": with_terminal_snr(rescaled(T), 0.01)}

if __name__ == "__main__":
    for name, s in SCHEDULES.items():
        ab = s.alpha_bar[-1]
        print(f"{name:31}: alpha_bar_T {ab:.2e}, end SNR {s.snr()[-1]:.2e},"
              f" signal scale {ab.sqrt():.3f}")
    s = SCHEDULES["copied, used at 100"]
    x0 = torch.full((1,), -1.0, dtype=torch.float64)  # a black pixel
    mean = s.alpha_bar[-1].sqrt() * x0
    print(f"copied: a black pixel at step {T} is N({float(mean):.3f}, "
          f"{float((1 - s.alpha_bar[-1]).sqrt()):.3f}^2), not N(0, 1)")
