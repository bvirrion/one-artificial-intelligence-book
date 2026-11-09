# Prices read on 2026-11-06 from Microsoft's public retail price list: Azure Blob Storage, Hot tier, locally redundant
# (LRS), region East US, in US dollars. They change; the arithmetic does not.
STORAGE = [(51_200, 0.0208), (512_000, 0.019968), (float("inf"), 0.019136)]  # GB-month price up to each GB total
WRITE, READ = 0.05 / 10_000, 0.004 / 10_000  # per operation
GB = 2**30  # we count a GB as 2**30 bytes; at 10**9 the storage line grows by 7 %


def storage_cost(gb):
    """A month of storing `gb` GB, tier by tier."""
    cost, below = 0.0, 0.0
    for upto, price in STORAGE:
        cost += (min(gb, upto) - below) * price
        below = upto
        if gb <= upto:
            break
    return cost


def bill(data_bytes, object_bytes, epochs):
    """Dollars for one month: storing the data, writing it once, and reading every object `epochs` times."""
    objects = -(-data_bytes // object_bytes)
    return {"objects": objects, "storage": storage_cost(data_bytes / GB), "writes": objects * WRITE,
            "reads": epochs * objects * READ}


print("100 TiB read 10 times in a month; prices of Azure Blob Hot LRS, East US, read 2026-11-06")
print("layout                               objects   storage $   writes $   reads $")
for name, size in (("one object per 4 KiB sample", 4096), ("1 MiB objects", 2**20), ("256 MiB shards", 2**28)):
    b = bill(100 * 2**40, size, 10)
    print(f"{name:28s}  {b['objects']:14,d}   {b['storage']:9,.0f}   {b['writes']:8,.0f}   {b['reads']:7,.0f}")
