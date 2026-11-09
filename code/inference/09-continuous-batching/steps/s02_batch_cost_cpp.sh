# The same decode step in C++, B sequences one after another, from lab/engine/forward.hpp at the fast flags.
set -e
ENGINE=../../../.lab-cache/engine
python -m lab.export --tier base > /dev/null
cat > "$ENGINE/batch_cost.cpp" <<'CPP'
#include "forward.hpp"
int main(int, char** argv) {
    Model m = load(argv[1]);
    Vec logits(m.vocab);
    for (int batch : {1, 2, 4, 8, 16, 32, 64}) {
        std::vector<Cache> caches(batch, Cache(m));
        double best = 1e30;
        for (int run = 0; run < 20; run++) {
            for (Cache& c : caches) c.position = 16;
            auto start = std::chrono::steady_clock::now();
            for (Cache& c : caches) step(m, c, 1, logits.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        std::printf("%d %.9f\n", batch, best);
    }
}
CPP
g++ -std=c++20 -O3 -march=haswell -ffast-math -DOAI_NO_MAIN -I ../../lab/engine -o "$ENGINE/batch_cost" \
    "$ENGINE/batch_cost.cpp"
"$ENGINE/batch_cost" "$ENGINE/base.oaiw" > "$ENGINE/batch_cost.txt"
python - "$ENGINE/batch_cost.txt" <<'PY'
import sys

from lab.servesim import fit_cost

points = [(int(b), float(s)) for b, s in (line.split() for line in open(sys.argv[1]))]
for batch, seconds in points:
    print(f"B = {batch:2}: {1000 * seconds:6.3f} ms per step, {1000 * seconds / batch:6.3f} ms per token")
cost = fit_cost(points)
print(f"fit: t_a = {1000 * cost.t_a:.3f} ms per step, t_b = {1000 * cost.t_b:.4f} ms per row")
PY
