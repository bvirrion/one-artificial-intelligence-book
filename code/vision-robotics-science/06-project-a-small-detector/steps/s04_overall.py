"""The aggregate: mAP at IoU 0.5 over the 2,000 test scenes with a bootstrap interval over
scenes, and the acceptance test on it alone."""
from s01_acceptance import accept
from smalldet import detect, slice_ap, test_set, trained

test = test_set()
found = detect(trained(), test)
overall = slice_ap(found, test)
print(f"mAP {overall[0]:.3f}, 95 % interval {overall[1][0]:.3f} to {overall[1][1]:.3f}")
ok, why = accept(overall, {})
print(f"acceptance on the aggregate: {'pass' if ok else 'FAIL: ' + '; '.join(why)}")
