"""A signed manifest for the marked audio file, checked as it is, after one byte of the file
changes, after a claim in the manifest is edited, and with the wrong key."""
from media import clip, mark_audio
from provenance import sign, verify, wav_bytes

if __name__ == "__main__":
    key, data = b"lab signing key 26", wav_bytes(mark_audio(clip()))
    claims = {"generator": "lab.speech formant synthesiser", "watermark": "media.py key 26",
              "made": "2026-11-15"}
    manifest = sign(data, claims, key)
    print(f"file {len(data):,} bytes, sha256 {manifest['sha256'][:16]}...")
    print("as made:          ", verify(data, manifest, key))
    edited = bytearray(data)
    edited[1000] ^= 1
    print("one bit changed:  ", verify(bytes(edited), manifest, key))
    forged = manifest | {"claims": claims | {"generator": "a microphone"}}
    print("claim edited:     ", verify(data, forged, key))
    print("someone else's key:", verify(data, manifest, b"another key"))
