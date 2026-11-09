// Exercise 8.6: the time of one step at each position, the model of lab/engine/forward.hpp at -O3 -ffast-math.
#include "forward.hpp"

int main(int argc, char** argv) {
    Model m = load(argv[1]);
    std::vector<double> best(m.block_size, 1e30);
    Vec logits(m.vocab);
    for (int run = 0; run < 50; run++) {
        Cache c(m);
        for (int t = 0; t < m.block_size; t++) {
            auto start = std::chrono::steady_clock::now();
            step(m, c, (t * 37) % 512, logits.data());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            best[t] = std::min(best[t], ms);
        }
    }
    for (int t : {0, 16, 32, 64, 96, 127}) std::printf("position %3d: %.4f ms\n", t, best[t]);
}
