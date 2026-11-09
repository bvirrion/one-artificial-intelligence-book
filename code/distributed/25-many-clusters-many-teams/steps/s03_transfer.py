"""A new file: what moving the data costs, at the link rate and egress price of sites.py."""
from sites import EGRESS, LINK, egress_dollars, jobs, transfer_hours

print(f"link {LINK * 8 / 1e9:.0f} Gb/s for one copy, egress ${EGRESS:.2f} per GB")
for tb in (0.1, 2, 20, 400):
    hours = transfer_hours(tb)
    print(f"{tb:6.1f} TB: {hours:6.1f} h ({hours / 24:4.1f} days) to copy, ${egress_dollars(tb):7,.0f} in egress")
work = jobs(seed=1)
longer = sum(transfer_hours(j.data_tb) > j.runtime for j in work)
print(f"jobs whose copy takes longer than their run: {longer} of {len(work)}")
