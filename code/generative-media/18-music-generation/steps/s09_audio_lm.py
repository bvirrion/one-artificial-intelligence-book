"""A GPT on codec tokens: the four codebooks of each frame predicted together, codebook q
delayed by q + 1 steps (MusicGen's delay pattern), 168 steps for a 4.1-s tune. Trained on
2,000 tunes (cached run); 40 clips it writes, decoded and transcribed."""

import gen
import lms
from lab import audio, codec

if __name__ == "__main__":
    model, run = lms.lm("audio")
    codec_model = codec.codec("init", lms.DATA)[0]
    steps = model.position.num_embeddings
    print(f"{run['params']:,} parameters, trained in {run['seconds'] / 60:.1f} min;"
          f" {steps} steps of {lms.Q} tokens a clip")
    print("loss " + ", ".join(f"{loss:.2f} at {step}" for step, loss in run["log"][2::3]))
    clips = [gen.sample_audio(model, 3000 + i) for i in range(40)]
    grid, r = gen.score_audio(clips, codec_model)
    print(f"onsets on the eighth-note grid: {grid:.1f}% on average")
    print(f"key {r[0]:.1f}%, beat {r[1]:.1f}%, cadence {r[2]:.1f}%, all three {r[3]:.1f}%")
    wave = codec.rvq_decode(codec_model, clips[0])
    info = audio.write_wav(audio.sound_path("18-music-generation", "audio_lm.wav"), wave)
    print(f"wrote audio_lm.wav: {info['seconds']:.2f} s")
