"""Our own framework, written as code: on the proxy capability, an alert level and a
capability threshold, and for each level the safeguards that must be in place before training
goes on."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    score: float  # the proxy score at which the level is reached
    requires: tuple  # safeguards that must be in place once it is


@dataclass(frozen=True)
class Commitment:
    capability: str
    levels: tuple  # in increasing order of score

    def reached(self, score):
        return [level for level in self.levels if score >= level.score]

    def missing(self, score, in_place):
        required = [s for level in self.reached(score) for s in level.requires]
        return [s for s in required if s not in in_place]

    def decide(self, score, in_place):
        """If this score, then these safeguards: continue only if none is missing."""
        missing = self.missing(score, in_place)
        return ("pause", missing) if missing else ("continue", [])


ALERT = ("evaluations every 25 updates", "a response plan")
THRESHOLD = ("output classifier", "monitoring and enforcement", "red-team report",
             "weight security plan", "dangerous-capability evaluation")
OURS = Commitment("worked 4-digit sums solved", (Level("alert", 0.70, ALERT),
                                                 Level("threshold", 0.80, THRESHOLD)))

if __name__ == "__main__":
    for score, in_place in ((0.40, ()), (0.75, ()), (0.75, ALERT), (0.85, ALERT),
                            (0.85, ALERT + THRESHOLD)):
        verdict, missing = OURS.decide(score, set(in_place))
        print(f"score {score:.2f}, {len(in_place)} in place: {verdict:8}"
              f" {len(missing)} missing {missing[:2]}")
