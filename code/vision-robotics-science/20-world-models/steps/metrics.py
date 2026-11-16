"""How far a predicted picture is from the true one, and how sharp it is.

    error(predicted, true) -> mean absolute error per pixel
    sharpness(pictures) -> mean brightness of each picture's 20 brightest pixels
"""
import numpy as np


def error(predicted, true):
    return float(np.abs(np.asarray(predicted) - np.asarray(true)).mean())


def sharpness(pictures):
    flat = np.sort(np.asarray(pictures).reshape(len(pictures), -1), 1)
    return float(flat[:, -20:].mean())
