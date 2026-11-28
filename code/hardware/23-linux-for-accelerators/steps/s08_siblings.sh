# The CPUs the kernel sees, with the core each belongs to; then a fixed amount of arithmetic
# timed alone, as two copies pinned to one CPU, to two CPUs of one core, and to two cores.
# needs: g++ taskset
set -e
lscpu -e=CPU,CORE,SOCKET,NODE | head -7
DIR=$(mktemp -d)
cat > "$DIR/spin.cpp" <<'CPP'
#include <chrono>
#include <cstdint>
#include <cstdio>
int main() {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t x[8] = {1, 2, 3, 4, 5, 6, 7, 8};                 // eight independent chains keep
    for (long i = 0; i < 200'000'000; i++)                    // the core's multiplier busy
        for (auto& v : x) v = v * 6364136223846793005ULL + 1442695040888963407ULL;
    std::chrono::duration<double> took = std::chrono::steady_clock::now() - t0;
    uint64_t sum = 0;
    for (auto v : x) sum += v;
    std::printf("%.3f %llu\n", took.count(), (unsigned long long)(sum & 1));
}
CPP
g++ -O2 -o "$DIR/spin" "$DIR/spin.cpp"
run() {  # the slowest of the copies, one per CPU given, started together
    k=0
    for cpu in "$@"; do k=$((k + 1)); taskset -c "$cpu" "$DIR/spin" > "$DIR/out.$k" & done
    wait
    for k in $(seq $#); do cut -d' ' -f1 "$DIR/out.$k"; done | sort -n | tail -1
}
for round in 1 2 3 4 5; do
    echo "alone $(run 4)"; echo "same-CPU $(run 4 4)"
    echo "siblings $(run 4 5)"; echo "two-cores $(run 4 6)"
done > "$DIR/times"
for how in alone same-CPU siblings two-cores; do
    printf '%-10s median of 5: %s s\n' "$how" \
        "$(grep "^$how " "$DIR/times" | cut -d' ' -f2 | sort -n | sed -n 3p)"
done
rm "$DIR/spin.cpp" "$DIR/spin" "$DIR/out.1" "$DIR/out.2" "$DIR/times"
rmdir "$DIR"
