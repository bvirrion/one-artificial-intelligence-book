"""Exercise 7: a run-rate measured on 28 days times 13 during a holiday dip. Daily revenue grows
steadily at 4% a month, and falls by a fifth for the 14 days of a holiday. Every input is invented."""
GROWTH = 1.04 ** (1 / 30)       # a day
DIP = (200, 214)                # the holiday's days
daily = [1.0 * GROWTH**d * (0.8 if DIP[0] <= d < DIP[1] else 1.0) for d in range(400)]


def run_rate(day):
    return 13 * sum(daily[day - 27:day + 1])


steady = 13 * sum(1.0 * GROWTH**d for d in range(186, 214))
for day in (199, 206, 213, 227, 241):
    print(f"day {day}: run-rate {run_rate(day):6.1f}")
print(f"without the holiday, day 213 would show {steady:.1f}; measured {run_rate(213):.1f}"
      f" ({run_rate(213) / steady - 1:+.1%})")
print(f"28 days x 13 = {28 * 13} days; a calendar month x 12 = 365 days")
