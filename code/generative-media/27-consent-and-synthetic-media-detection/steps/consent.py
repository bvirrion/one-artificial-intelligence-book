"""Chapter 27's consent records for synthetic voices, and a voice service that checks them.
Our formant synthesiser stands in for chapter 19's text-to-speech; the voices are lab.speech's
six synthetic speakers, given consenting owners for the example."""
from dataclasses import dataclass, field
from datetime import date

from lab import speech


@dataclass
class ConsentRecord:
    """Who agreed that their voice may be synthesised, for what, until when; revocable."""
    voice: str
    owner: str
    uses: tuple
    until: date
    revoked: date | None = None

    def allows(self, use, today):
        live = self.revoked is None or today < self.revoked
        return live and use in self.uses and today <= self.until


@dataclass
class VoiceService:
    """Enrol a voice, then synthesise in it. With check_each_time False, consent is checked at
    enrolment only, and an enrolled voice stays usable from the cache."""
    records: dict
    check_each_time: bool = True
    cache: dict = field(default_factory=dict)
    made: list = field(default_factory=list)

    def check(self, voice, use, today):
        record = self.records.get(voice)
        return record is not None and record.allows(use, today)

    def enrol(self, voice, use, today):
        if not self.check(voice, use, today):
            return f"refused: no consent for {voice}, {use}"
        self.cache[voice] = speech.BY_NAME[voice]  # the cloned voice: here its parameters
        return f"enrolled {voice}"

    def say(self, voice, use, today, seed=0):
        if voice not in self.cache:
            return "refused: voice not enrolled"
        if self.check_each_time and not self.check(voice, use, today):
            return f"refused: consent for {voice}, {use}, not valid on {today}"
        u = speech.utterance(seed, self.cache[voice], (3, 4))
        self.made.append((voice, use, today, u.text))
        return f"made {u.seconds:.1f} s in {voice}: {u.text!r}"

    def revoke(self, voice, today):
        self.records[voice].revoked = today
