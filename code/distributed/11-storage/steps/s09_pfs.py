import numpy as np

SERVERS, SERVER_GBS, CLIENT_GBS, FILE_GB = 16, 1.0, 4.0, 1.0  # 16 data servers of 1 GB/s; clients of 4 GB/s


def read_time(clients, stripes, seed=0):
    """Seconds for `clients` clients to each read their own file, striped over `stripes` servers round robin from a
    random first server. A server serves its bytes at SERVER_GBS; a client cannot read faster than CLIENT_GBS."""
    first = np.random.default_rng(seed).integers(0, SERVERS, clients)
    load = np.zeros(SERVERS)  # GB each server must send
    for f in first:
        for k in range(stripes):
            load[(f + k) % SERVERS] += FILE_GB / stripes
    return max(load.max() / SERVER_GBS, FILE_GB / CLIENT_GBS)


print("simulated: 16 data servers of 1 GB/s, clients of 4 GB/s, one 1 GB file per client")
print("stripe count   1 client, GB/s   32 clients, GB/s in all")
for stripes in (1, 2, 4, 8, 16):
    one, many = FILE_GB / read_time(1, stripes), 32 * FILE_GB / read_time(32, stripes)
    print(f"{stripes:12d}   {one:14.1f}   {many:23.1f}")
