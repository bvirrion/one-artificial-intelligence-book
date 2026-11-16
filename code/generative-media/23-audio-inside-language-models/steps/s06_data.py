"""Less data (cached runs): the units and the features routes trained on 750 sentences instead
of 3,000, the same 1,500 steps."""
from s05_speech_in import line

if __name__ == "__main__":
    for kind in ("units", "features"):
        print(line(kind, 750))
