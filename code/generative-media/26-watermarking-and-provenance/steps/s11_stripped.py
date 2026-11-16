"""The same file with its manifest dropped, and re-encoded at 8 kHz, as a platform's upload
might do: what can be said about each, by the manifest and by the watermark."""
from lab import audio
from media import clip, detect_audio, mark_audio
from provenance import sign, verify, wav_bytes

if __name__ == "__main__":
    key, marked = b"lab signing key 26", mark_audio(clip())
    manifest = sign(wav_bytes(marked), {"generator": "lab.speech"}, key)
    small = audio.resample(marked, 16000, 8000)
    print("manifest dropped: ", verify(wav_bytes(marked), None, key))
    print("re-encoded:       ", verify(wav_bytes(small, 8000), manifest, key))
    back = audio.resample(small, 8000, 16000)[: len(marked)]
    print(f"watermark after re-encoding: z {detect_audio(back):.2f}")
    print(f"an unmarked clip, no manifest: z {detect_audio(clip(seed=27_000)):.2f}; ",
          verify(wav_bytes(clip(seed=27_000)), None, key))
