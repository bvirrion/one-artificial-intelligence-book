"""The weights at rest: a manifest of digests signed with a key, and a sealed file that only a
holder of the key can open. The cipher is a toy (a SHAKE-256 keystream with an HMAC tag),
written for the lesson with the standard library; a real store uses AES-GCM and a key
service."""
import hashlib
import hmac
import io

import torch


def manifest(state):
    """One SHA-256 digest per tensor, over its raw bytes."""
    return {name: hashlib.sha256(t.numpy().tobytes()).hexdigest()
            for name, t in state.items()}


def sign(entries, key):
    text = "\n".join(f"{name} {digest}" for name, digest in sorted(entries.items()))
    return hmac.new(key, text.encode(), "sha256").hexdigest()


def load_checked(state, entries, signature, key):
    """Refuse the weights unless the manifest is signed by the key and all tensors match."""
    if not hmac.compare_digest(sign(entries, key), signature):
        raise PermissionError("manifest: signature does not match")
    bad = [name for name, digest in manifest(state).items() if entries.get(name) != digest]
    if bad or set(entries) != set(state):
        raise PermissionError(f"weights: {len(bad)} tensor(s) differ from the manifest {bad}")
    return state


def _stream(key, nonce, n):
    return hashlib.shake_256(key + nonce).digest(n)


def seal(state, key, nonce=b"0"):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    plain = buffer.getvalue()
    body = bytes(a ^ b for a, b in zip(plain, _stream(key, nonce, len(plain)), strict=True))
    return nonce, body, hmac.new(key, nonce + body, "sha256").digest()


def unseal(sealed, key):
    nonce, body, tag = sealed
    if not hmac.compare_digest(hmac.new(key, nonce + body, "sha256").digest(), tag):
        raise PermissionError("sealed weights: wrong key or altered file")
    plain = bytes(a ^ b for a, b in zip(body, _stream(key, nonce, len(body)), strict=True))
    return torch.load(io.BytesIO(plain), weights_only=True)
