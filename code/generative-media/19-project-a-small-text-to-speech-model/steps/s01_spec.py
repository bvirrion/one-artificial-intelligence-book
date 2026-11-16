"""The acceptance bar, written before the run: each measure, its threshold, and on what."""
BAR = {
    # measure: (threshold, direction, on what)
    "WER of S3's synthesised sentences (%)": (40.0, "at most", "30 held-out sentences"),
    "WER over the originals (points)": (15.0, "at most", "the same sentences said by S3"),
    "speaker score against S3": (0.85, "at least", "chapter 16's encoder, S3's centroid"),
    "fine detail / the originals'": (0.5, "at least", "chapter 14's measure, same sentences"),
    "real-time factor, one thread": (0.1, "at most", "text to waveform, the same sentences"),
    "WER on unseen words (%)": (60.0, "at most", "30 sentences of held-out words"),
}


def passes(measure, value):
    threshold, direction, _ = BAR[measure]
    return value <= threshold if direction == "at most" else value >= threshold


if __name__ == "__main__":
    for measure, (threshold, direction, where) in BAR.items():
        print(f"{measure:<40} {direction} {threshold:6.2f}   ({where})")
