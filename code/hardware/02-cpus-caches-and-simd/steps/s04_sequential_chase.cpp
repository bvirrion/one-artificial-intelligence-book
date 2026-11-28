// Pointer chasing: each load's address is the value of the load before, so loads cannot
// overlap. One node per 64-byte line, visited in a random cycle; the time a load, against
// the bytes the cycle covers.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

struct alignas(64) Node {  // one cache line
    uint32_t next;
};

std::vector<Node> random_cycle(uint32_t n, std::mt19937_64& rng) {
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; i++) order[i] = i;
    for (uint32_t i = n - 1; i > 0; i--)  // Sattolo's shuffle: one cycle through every node
        std::swap(order[i], order[std::uniform_int_distribution<uint32_t>(0, i - 1)(rng)]);
    std::vector<Node> nodes(n);
    for (uint32_t i = 0; i < n; i++) nodes[order[i]].next = order[(i + 1) % n];
    return nodes;
}

std::vector<Node> sequential_cycle(uint32_t n) {  // node i points to node i + 1
    std::vector<Node> nodes(n);
    for (uint32_t i = 0; i < n; i++) nodes[i].next = (i + 1) % n;
    return nodes;
}

double ns_per_load(const std::vector<Node>& nodes, long loads) {
    uint32_t p = 0;
    for (size_t k = 0; k < nodes.size(); k++) p = nodes[p].next;  // warm up: one lap
    auto t0 = std::chrono::steady_clock::now();
    for (long k = 0; k < loads; k++) p = nodes[p].next;
    std::chrono::duration<double, std::nano> took = std::chrono::steady_clock::now() - t0;
    if (p == 0xFFFFFFFF) std::printf("unreachable\n");  // p is used: the chase stays
    return took.count() / loads;
}

int main() {
    std::mt19937_64 rng(0);
    for (long bytes = 4096; bytes <= (256L << 20); bytes *= 2) {
        double random = ns_per_load(random_cycle(bytes / 64, rng), 1 << 24);
        double in_order = ns_per_load(sequential_cycle(bytes / 64), 1 << 24);
        std::printf("%9ld KiB %7.1f ns a load in random order, %5.1f in address order\n",
                    bytes / 1024, random, in_order);
    }
}
