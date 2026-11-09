"""Exercise 3: the unseen category, ignored. Who are those rows, and what does the model say about them?"""
import common  # noqa: F401
from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import with_flag
from s09_models import FINAL, split


def main():
    fit, _, last = split(with_flag(campaign()))
    model = pipeline(FINAL).fit(fit[FINAL], fit["y"])
    gig = last[last["job"] == "gig"]
    other = last[last["job"] != "gig"]
    return len(gig), float(gig["y"].mean()), float(model.predict_proba(gig[FINAL])[:, 1].mean()), \
        float(model.predict_proba(other[FINAL])[:, 1].mean()), float(other["y"].mean())


if __name__ == "__main__":
    n, share, predicted, other_predicted, other_share = main()
    print(f"gig rows {n}, share of yes {share:.3f}, mean predicted {predicted:.3f}")
    print(f"other rows: share of yes {other_share:.3f}, mean predicted {other_predicted:.3f}")
