"""Weekend problem: a delivery robot in a tunnel. Random-acceleration model (white noise of
density q = 0.01 m^2/s^3 on the acceleration), a position fix every second (sd 0.5 m), and a
tunnel from 60 s to 90 s with no fixes. 400 drives share one gain schedule, so the filter
runs on all of them at once. Every part of the problem."""
import numpy as np

DT, Q, R, STEPS, RUNS = 0.1, 0.01, 0.5**2, 1200, 400
F = np.array([[1.0, DT], [0.0, 1.0]])
QD = Q * np.array([[DT**3 / 3, DT**2 / 2], [DT**2 / 2, DT]])
ENTRY, EXIT = 599, 899                     # last fix before the tunnel; last step inside it


def run(odometry_sd=None, outlier=None):
    """Errors (STEPS, RUNS), the filter's covariances, and the NIS of every position fix."""
    rng = np.random.default_rng(0)
    truth, est, P = np.zeros((RUNS, 2)), np.zeros((RUNS, 2)), np.diag([0.01, 0.01])
    chol, errors, covs, nis = np.linalg.cholesky(QD), [], [], {}
    for k in range(STEPS):
        truth = truth @ F.T + rng.standard_normal((RUNS, 2)) @ chol.T
        est, P = est @ F.T, F @ P @ F.T + QD
        updates = [(np.array([0.0, 1.0]), odometry_sd**2, truth[:, 1])] if odometry_sd else []
        if (k + 1) % 10 == 0 and not ENTRY < k <= EXIT:
            updates.append((np.array([1.0, 0.0]), R, truth[:, 0]))
        for h, r, true in updates:
            z = true + rng.normal(0, np.sqrt(r), RUNS)
            if h[0] == 1 and outlier and k == outlier[0]:
                z = z + outlier[1]
            s = h @ P @ h + r
            if h[0] == 1:
                nis[k] = (z - est @ h) ** 2 / s
            gain = P @ h / s
            est, P = est + np.outer(z - est @ h, gain), P - np.outer(gain, h @ P)
        errors.append(est[:, 0] - truth[:, 0])
        covs.append(P.copy())
    return np.array(errors), np.array(covs), nis


errors, covs, nis = run()
prior = (F @ covs[ENTRY - 1] @ F.T + QD)[0, 0]          # one step before the fix at 59.9 s
print(f"part 1: before the fix at 60 s, sd {np.sqrt(prior):.4f} m; gain "
      f"{prior / (prior + R):.4f}; after it, sd {np.sqrt(covs[ENTRY][0, 0]):.4f} m")
P0, T = covs[ENTRY], (EXIT - ENTRY) * DT
law = P0[0, 0] + 2 * T * P0[0, 1] + T * T * P0[1, 1] + Q * T**3 / 3
print(f"part 2: at entry sd {np.sqrt(P0[0, 0]):.3f} m, speed sd {np.sqrt(P0[1, 1]):.4f} m/s; "
      f"after {T:.0f} s the filter's sd {np.sqrt(covs[EXIT][0, 0]):.3f} m, the law {np.sqrt(law):.3f} m")
print(f"part 2: the cube term alone {np.sqrt(Q * T**3 / 3):.3f} m; measured rms error over "
      f"{RUNS} drives {np.sqrt(np.mean(errors[EXIT] ** 2)):.3f} m")
for k, when in ((499, "at 50 s"), (909, "first fix after the tunnel")):
    _, _, flagged = run(outlier=(k, 3.0))
    print(f"part 3: a fix 3 m off {when}: NIS above 3.84 in {np.mean(flagged[k] > 3.84):.1%} of "
          f"drives (no outlier: {np.mean(nis[k] > 3.84):.1%})")
errors_odo, covs_odo, _ = run(odometry_sd=0.05)
print(f"part 4: with wheel odometry (0.05 m/s at 10 Hz), sd after the tunnel "
      f"{np.sqrt(covs_odo[EXIT][0, 0]):.3f} m; measured {np.sqrt(np.mean(errors_odo[EXIT] ** 2)):.3f} m")
