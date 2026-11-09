from s02_confusion import confusion, scored


def report(y, guess):
    """Precision, recall and F1, with a zero where a ratio has no cases."""
    tp, fp, fn, _ = confusion(y, guess)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


if __name__ == "__main__":
    y, score = scored()
    precision, recall, f1 = report(y, score >= 0.5)
    print(f"precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}")
