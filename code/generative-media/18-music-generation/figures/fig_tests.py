"""Chart data: music-test pass rates of the events model, the two audio-token models, and the
held-out tunes through the codec, the samples of s10."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import gen  # noqa: E402
import lms  # noqa: E402
import music  # noqa: E402
from lab import codec  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
codec_model = codec.codec("init", lms.DATA)[0]
rows = [("events", gen.score_events([gen.sample_events(lms.lm("events")[0], 1000 + i)
                                     for i in range(200)])[1])]
for name in ("audio", "audio_big"):
    model = lms.lm(name)[0]
    rows.append((name, gen.score_audio([gen.sample_audio(model, 3000 + i) for i in range(40)],
                                       codec_model)[1]))
real = [codec.rvq_encode(codec_model, music.render(music.tune(90_000 + i)[1])) for i in range(40)]
rows.append(("codec", gen.score_audio(real, codec_model)[1]))
with open(OUT / "tests.csv", "w", encoding="utf8") as f:
    f.write("model,key,beat,cadence,all\n")
    for name, r in rows:
        f.write(f"{name}," + ",".join(f"{x:.1f}" for x in r) + "\n")
