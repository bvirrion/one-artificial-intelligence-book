"""The acceptance test, written before the detector: the overall mAP must be above a bar
and no slice may be below a floor, each judged with its 95 % interval, so that noise
neither passes a bad detector nor fails a good one. Checked here on made-up scores."""
BAR, FLOOR = 0.75, 0.5


def accept(overall, slices, bar=BAR, floor=FLOOR):
    """overall: (mAP, (low, high)); slices: {name: (AP, (low, high))} -> (verdict, why)."""
    why = []
    if overall[1][0] < bar:
        why.append(f"overall {overall[0]:.3f}, interval reaches {overall[1][0]:.3f} < {bar}")
    for name, (ap, (_, high)) in slices.items():
        if high < floor:
            why.append(f"slice {name} at {ap:.3f}, whole interval below {floor}")
    return not why, why


if __name__ == "__main__":
    cases = {"good": ((0.82, (0.80, 0.84)), {"small": (0.61, (0.55, 0.67))}),
             "noisy slice": ((0.82, (0.80, 0.84)), {"small": (0.45, (0.30, 0.60))}),
             "bad slice": ((0.82, (0.80, 0.84)), {"small": (0.21, (0.15, 0.28))}),
             "bad overall": ((0.76, (0.72, 0.80)), {})}
    for name, (overall, slices) in cases.items():
        ok, why = accept(overall, slices)
        print(f"{name:>11}: {'pass' if ok else 'FAIL: ' + '; '.join(why)}")
