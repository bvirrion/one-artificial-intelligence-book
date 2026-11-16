"""A cart on a straight track for 60 s, 10 readings a second. Its wheel odometry measures
speed with noise and reads 5 % high (a worn wheel, `wear`); a position sensor reads the
position with an error of 0.5 m. Dead reckoning sums the odometry; averaging takes the mean
of the two."""
import numpy as np

DT, STEPS, Q_SPEED, R_POS = 0.1, 600, 0.3, 0.5


def drive(seed, wear=1.05):
    """True positions, odometry speeds and position readings, each (STEPS,)."""
    rng = np.random.default_rng(seed)
    speed = 1.0 + np.cumsum(rng.normal(0, 0.05, STEPS))           # the true speed wanders
    x = np.cumsum(speed * DT)
    odometry = wear * speed + rng.normal(0, Q_SPEED, STEPS)
    return x, odometry, x + rng.normal(0, R_POS, STEPS)


def rms(error):
    return float(np.sqrt(np.mean(np.square(error))))


if __name__ == "__main__":
    x, odometry, readings = drive(0)
    dead = np.cumsum(odometry * DT)
    print(f"after 60 s: true {x[-1]:.2f} m, dead reckoning {dead[-1]:.2f} m")
    print(f"rms error: dead reckoning {rms(dead - x):.3f} m, readings "
          f"{rms(readings - x):.3f} m, their average {rms((dead + readings) / 2 - x):.3f} m")
