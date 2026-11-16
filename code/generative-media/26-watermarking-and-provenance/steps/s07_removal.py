"""Two ways to re-make the sound instead of editing it: chapter 23's speech codec and chapter
10's GAN vocoder. The detector after each, and how close each copy is to the marked file."""
from lab import audio
from media import clip, detect_audio, mark_audio, transforms

if __name__ == "__main__":
    marked = mark_audio(clip())
    for name, change in list(transforms().items())[3:]:
        copy = change(marked)
        print(f"{name:<20} z {detect_audio(copy):5.2f}"
              f"   copy against the marked file: SNR {audio.snr_db(marked, copy):5.1f} dB")
