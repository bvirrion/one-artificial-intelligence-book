"""The acceptance bar, written before the run: each measure, its threshold, and why."""
BAR = {
    # measure: (threshold, direction, on what)
    "spectral convergence": (0.50, "at most", "new utterances of the six training voices"),
    "log-mel error (nats)": (1.40, "at most", "the same utterances"),
    "vowel accuracy, points under the originals": (2.0, "at most", "chapter 8's vowel rule"),
    "real-time factor, one thread": (0.5, "at most", "the same utterances, fastest of 3 runs"),
    "held-out voice: log-mel error / in-voice": (1.2, "at most", "a seventh voice, S7"),
    "output for silence (dBFS)": (-50.0, "at most", "one second of all-floor frames"),
}


def passes(measure, value):
    threshold, direction, _ = BAR[measure]
    return value <= threshold if direction == "at most" else value >= threshold


if __name__ == "__main__":
    for measure, (threshold, direction, where) in BAR.items():
        print(f"{measure:<44} {direction} {threshold:6.2f}   ({where})")
