"""The randomisation ranges of ch. 18, as one knob. Width 0 is the plain simulator; width 1
covers the rod, joint and delay we expect on the robot; width 2 doubles every range.

    ranges(width) -> {field: (low, high)} for sac.trained
"""


def ranges(width):
    return {
        "mass": (1.0 - 0.1 * width, 1.0 + 0.4 * width),  # kg
        "viscous": (0.0, 0.3 * width),  # N m s / rad
        "coulomb": (0.0, 0.3 * width),  # N m
        "delay": (0.0, 0.04 * width),  # s
        "noise": (0.0, 0.2 * width),  # N m
    }
