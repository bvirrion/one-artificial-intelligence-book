"""Programs that listen: the key, beat and cadence tests on 200 tunes of the grammar never
seen in training, and on 200 tunes the model writes."""

import gen
import lms
import music
import music_checks as checks

if __name__ == "__main__":
    real = gen.rates([checks.tests(music.tune(90_000 + i)[1]) for i in range(200)])
    model = lms.lm("events")[0]
    formed, made = gen.score_events([gen.sample_events(model, 1000 + i) for i in range(200)])
    print("                    key     beat    cadence   all three")
    for label, r in (("grammar, held out", real), ("events model", made)):
        print(f"{label:<18} {r[0]:5.1f}%  {r[1]:5.1f}%  {r[2]:6.1f}%   {r[3]:6.1f}%")
    print(f"well formed: {formed:.1f}% of the model's tunes")
