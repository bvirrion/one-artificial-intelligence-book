# The NUMA nodes the kernel sees: each node's CPUs, its memory, and the distances from it to
# every node (10 means local).
for node in /sys/devices/system/node/node[0-9]*; do
    echo "$(basename "$node"): CPUs $(cat "$node/cpulist"), distances $(cat "$node/distance")"
    grep MemTotal "$node/meminfo" | sed 's/  */ /g'
done
echo "nodes possible: $(cat /sys/devices/system/node/possible)"
