from torch.utils.data import DistributedSampler

data = list(range(10))  # ten examples; the sampler only needs their number
for shuffle in (False, True):
    print(f"shuffle={shuffle}")
    for rank in range(4):
        sampler = DistributedSampler(data, num_replicas=4, rank=rank, shuffle=shuffle, seed=0)
        print(f"  rank {rank}: {list(sampler)}")
