"""S1's owner revokes consent. A service that checked only at enrolment keeps speaking in S1
from its cache; one that checks before every synthesis stops. Neither unmakes clips made."""
from datetime import date

from consent import ConsentRecord, VoiceService

if __name__ == "__main__":
    for each_time in (False, True):
        record = ConsentRecord("S1", "owner of S1", ("assistant",), until=date(2027, 6, 30))
        service = VoiceService({"S1": record}, check_each_time=each_time)
        service.enrol("S1", "assistant", date(2026, 9, 1))
        service.say("S1", "assistant", date(2026, 10, 1), seed=1)
        service.revoke("S1", date(2026, 11, 1))
        after = service.say("S1", "assistant", date(2026, 11, 15), seed=2)
        label = "check before every synthesis" if each_time else "check at enrolment only"
        print(f"{label}:")
        print(f"   after revocation: {after}")
        print(f"   voice still cached: {'S1' in service.cache};"
              f" clips made in S1 so far: {len(service.made)}")
