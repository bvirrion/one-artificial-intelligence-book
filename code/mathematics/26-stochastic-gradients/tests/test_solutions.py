"""The numbers the solutions quote, recomputed from the exercise scripts."""
import runpy
from pathlib import Path

EX = Path(__file__).resolve().parents[1] / "exercises"


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def check(out, pieces):
    for piece in pieces:
        assert piece in out, piece


def test_unbiased(capsys):
    check(run("unbiased", capsys), ["100 minibatch gradients: distance to the full gradient 0.2475",
                                    "1000 minibatch gradients: distance to the full gradient 0.0803",
                                    "10000 minibatch gradients: distance to the full gradient 0.0246",
                                    "one minibatch: 2.1893"])


def test_epochs(capsys):
    check(run("epochs", capsys), ["with replacement 0.3639", "with replacement 0.3680",
                                  "n =   1000, rate 0.01, 300 passes: excess with shuffling 6.4e-05, with replacement 6.1e-04",
                                  "n =   1000, rate 0.1, 300 passes: excess with shuffling 3.8e-03, with replacement 4.5e-03",
                                  "n = 100000, rate 0.1, 6 passes: excess with shuffling 5.1e-03, with replacement 5.7e-03",
                                  "n = 100000, rate 0.01, 6 passes: excess with shuffling 2.5e-04, with replacement 4.0e-04"])


def test_batch_loss(capsys):
    check(run("batch_loss", capsys), ["B =   8: sd of the minibatch loss at the optimum 0.1251",
                                      "B =  32: sd of the minibatch loss at the optimum 0.0629",
                                      "B = 128: sd of the minibatch loss at the optimum 0.0313",
                                      "running average 0.99: sd 0.0047   predicted 0.0044"])


def test_floor1d(capsys):
    check(run("floor1d", capsys), ["mean e^2 0.0521   eta h s^2 / (2 - eta h) = 0.0526",
                                   "mean e^2 0.3322   eta h s^2 / (2 - eta h) = 0.3333",
                                   "mean e^2 0.9985", "mean e^2 2.9954   eta h s^2 / (2 - eta h) = 3.0000"])


def test_schedules(capsys):
    check(run("rate_schedules", capsys), ["^0.5: sum of rates over 8 passes    296.9", "1.2e-03  6.4e-04  2.9e-04  1.6e-04",
                                     "6.6e-05  5.4e-05  7.9e-06  2.9e-06", "^2.0: sum of rates over 8 passes     10.0",
                                     "2.5e-03  2.3e-03  2.2e-03  2.2e-03"])


def test_linear_scaling(capsys):
    check(run("linear_scaling", capsys), ["rate 0.05: excess after 0.1 pass 2.1e-03, after 1 3.7e-03, mean over pass 4 3.2e-03",
                                          "mean over pass 4 3.3e-03", "mean over pass 4 3.4e-03",
                                          "mean over pass 4 4.4e-03", "B = 1024, rate 1.6 : excess after 0.1 pass 2.7e+06"])


def test_copies(capsys):
    check(run("copies", capsys), ["100,000 distinct: SGD after 312 steps of 32, excess 4.6e-03",
                                  "10,000 copied ten times: SGD after 312 steps of 32, excess 5.8e-03",
                                  "10,000 once: SGD after 312 steps of 32, excess 4.4e-03",
                                  "largest difference between the two runs 2.1e-15"])


def test_escape(capsys):
    check(run("escape", capsys), ["rate 0.003: median steps to |w| > 0.5    315   linear guess    275",
                                  "rate 0.01 : median steps to |w| > 0.5     82   linear guess     68",
                                  "rate 0.03 : median steps to |w| > 0.5     25   linear guess     19",
                                  "median times rate 0.95", "median times rate 0.82", "median times rate 0.75"])


def test_budget(capsys):
    check(run("budget", capsys), ["sigma^2 = 0.2505, tr = 7.986, mu = 0.1985, L = 1.9957, k = 10.06, E0 = 4.272",
                                  "target 1e-02: full  8 passes, 8.00e+05", "(bound 1.52e+06)", "3.84e+03 (bound 6.81e+03)",
                                  "target 1e-03: full 14 passes, 1.40e+06", "5.12e+04 (bound 9.13e+04)",
                                  "target 1e-04: full 19 passes, 1.90e+06", "6.88e+05 (bound 1.14e+06)",
                                  "target 1e-05: full 25 passes, 2.50e+06", "(bound 3.26e+06)", "8.82e+06 (bound 1.38e+07)"])
