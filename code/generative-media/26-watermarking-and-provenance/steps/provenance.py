"""Chapter 26's provenance manifest: a record of who made a file and how, bound to the file by
its SHA-256 hash and signed. HMAC with a secret key stands in for the public-key signature
a real standard uses: here only the key's holder can sign, and also only it can verify."""
import hashlib
import hmac
import io
import json
import wave

import numpy as np


def wav_bytes(x, sr=16000):
    """The bytes of a 16-bit WAV file of the wave x."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def sign(data, claims, key):
    manifest = {"sha256": hashlib.sha256(data).hexdigest(), "claims": claims}
    body = json.dumps(manifest, sort_keys=True).encode()
    return manifest | {"signature": hmac.new(key, body, "sha256").hexdigest()}


def verify(data, manifest, key):
    """What the manifest proves about data: nothing without one; else whether it is signed by
    the key's holder and whether it describes these exact bytes."""
    if manifest is None:
        return "no manifest: nothing is proved, either way"
    body = {k: v for k, v in manifest.items() if k != "signature"}
    good = hmac.new(key, json.dumps(body, sort_keys=True).encode(), "sha256").hexdigest()
    if not hmac.compare_digest(good, manifest["signature"]):
        return "signature invalid: the manifest was changed or signed by someone else"
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        return "signature valid, but the file is not the one it describes"
    return "valid: signed by the key's holder, file unchanged"
