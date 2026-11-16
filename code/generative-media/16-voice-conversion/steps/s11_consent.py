"""The check every conversion runs before it starts: the target voice must be in a registry of
voices whose owners agreed to this use. Here every voice is synthetic, and the registry holds
the six speakers of lab.speech, each with a record of what it may be used for."""

from dataclasses import dataclass

import vc
from measure import centroid, convert, sources


@dataclass(frozen=True)
class Consent:
    voice: str
    owner: str
    uses: tuple
    expires: str


REGISTRY = {
    s: Consent(s, "lab.speech (synthetic, no person)", ("conversion", "teaching"), "never")
    for s in ("S1", "S2", "S3", "S4", "S5", "S6")
}


def checked_convert(model, enc, frames, target, use="conversion"):
    """Convert frames to `target` only if the registry allows that use of that voice."""
    record = REGISTRY.get(target)
    if record is None or use not in record.uses:
        raise PermissionError(f"no consent on record for {use} of voice {target!r}")
    return convert(model, frames, centroid(enc, target))


if __name__ == "__main__":
    enc, model = vc.speaker()[0], vc.converter(4)[0]
    frames = sources("S2")[0]
    for target, use in (("S5", "conversion"), ("R7", "conversion"), ("S5", "advertising")):
        try:
            out = checked_convert(model, enc, frames, target, use)
            print(f"{use} to {target}: done, {out.shape[0]} frames")
        except PermissionError as e:
            print(f"{use} to {target}: refused ({e})")
    print(f"registry: {len(REGISTRY)} voices; S5's owner: {REGISTRY['S5'].owner}")
