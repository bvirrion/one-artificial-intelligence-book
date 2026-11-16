"""One generated utterance of lab.speech: its length, level, and where each phoneme is."""
from lab import audio, speech

u = speech.utterance(4, speaker="S1")
print(f"text: {u.text!r}; speaker {u.speaker}, f0 {speech.BY_NAME[u.speaker].f0:.0f} Hz")
print(f"{len(u.wave)} samples at {u.sr} Hz = {u.seconds:.3f} s; "
      f"RMS {audio.rms_dbfs(u.wave):.2f} "
      f"dBFS, peak {audio.peak_dbfs(u.wave):.2f} dBFS")
print("first phonemes, ms:",
      " ".join(f"{p} {s * 1000:.0f}-{e * 1000:.0f}" for p, s, e in u.alignment[:6]))
for word, start, end in u.words:
    print(f"{word:>10}: samples {round(start * u.sr):6d} to {round(end * u.sr):6d}")
info = audio.write_wav(audio.sound_path("07-sound-as-data", "utterance_4.wav"), u.wave)
print(f"wrote utterance_4.wav: {info['seconds']:.2f} s, {info['clipped']} samples clipped")
