"""Exercise 8: when does a filter beat calling everyone? The formula, and the rates measured at the chosen threshold."""
import common  # noqa: F401
from s09_models import FINAL
from s10_threshold import COST, GAIN, fitted


def per_row(a, b, prevalence):
    """Expected profit per row of calling only the flagged rows, for sensitivity a and specificity b."""
    return a * prevalence * GAIN - COST * (a * prevalence + (1 - b) * (1 - prevalence))


def main(threshold=0.07):
    model, _, last = fitted()
    y, flag = last["y"].to_numpy(), model.predict_proba(last[FINAL])[:, 1] >= threshold
    a, b, prevalence = float(flag[y == 1].mean()), float(1 - flag[y == 0].mean()), float(y.mean())
    return a, b, prevalence, 1000 * per_row(a, b, prevalence), 1000 * (prevalence * GAIN - COST)


if __name__ == "__main__":
    a, b, p, model, everyone = main()
    print(f"sensitivity {a:.3f} specificity {b:.3f} share {p:.3f}:", end=" ")
    print(f"filter {model:.0f}, everyone {everyone:.0f} per 1000")
