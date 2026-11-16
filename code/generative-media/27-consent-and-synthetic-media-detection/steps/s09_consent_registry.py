"""Consent records for two synthetic voices, and the check a voice service runs before it
synthesises: an allowed use, an unlisted use, an expired record, and a voice with no record."""
from datetime import date

from consent import ConsentRecord, VoiceService

if __name__ == "__main__":
    records = {"S1": ConsentRecord("S1", "owner of S1", ("audiobook", "assistant"),
                                   until=date(2027, 6, 30)),
               "S2": ConsentRecord("S2", "owner of S2", ("audiobook",),
                                   until=date(2026, 6, 30))}
    service, today = VoiceService(records), date(2026, 11, 15)
    for voice in ("S1", "S2", "S3"):
        print(service.enrol(voice, "audiobook", date(2026, 1, 10)))
    for voice, use in (("S1", "audiobook"), ("S1", "advertising"), ("S2", "audiobook"),
                       ("S3", "audiobook")):
        print(f"{voice} {use:<11}", service.say(voice, use, today))
