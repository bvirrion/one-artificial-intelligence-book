// Each part of a token of BASE timed alone, with BASE's shapes: where a token's time goes.
#include "../../../lab/engine/forward.hpp"  // chapter 8's model, kernels and loader

template <class F> double us(F f, int repeats = 4000) {  // mean microseconds of f, warm
    f();
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; r++) f();
    std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
    return took.count() / repeats;
}

int main() {
    Model m = load("../../../.lab-cache/engine/base.oaiw");
    const Block& b = m.blocks[0];
    int d = m.d, ff = m.ff, L = m.layers;
    Vec x(d, 0.1f), y(m.vocab), h(ff, 0.1f), g(ff), logits(m.vocab);
    for (int i = 0; i < ff; i++) h[i] = 0.1f * (i % 61 - 30);  // values from -3 to 3
    Cache c(m);
    for (int i = 0; i < 64; i++) step(m, c, 330, logits.data());  // a sequence at position 64
    double token = us([&] { c.position = 64, step(m, c, 330, logits.data()); });
    double parts[] = {
        (2 * L + 1) * us([&] { layer_norm(b.norm1, x.data(), y.data(), d); }),
        3 * L * us([&] { matvec(b.query, x.data(), y.data(), d, d); }),
        L * us([&] { matvec(b.out, x.data(), y.data(), d, d); }),
        L * us([&] { matvec(b.ff1, x.data(), h.data(), ff, d); }),
        L * us([&] {
            for (int i = 0; i < ff; i++)
                g[i] = 0.5f * h[i] * (1.0f + std::erf(h[i] * 0.70710678f));
        }),
        L * us([&] { matvec(b.ff2, h.data(), y.data(), d, ff); }),
        us([&] { matvec(m.head, x.data(), logits.data(), m.vocab, d); })};
    const char* names[] = {"layer norms", "query, key, value", "output projection",
                           "feed-forward in", "GELU", "feed-forward out", "head"};
    double rest = token;
    std::printf("part                    us a token   share\n");
    for (int k = 0; k < 7; k++) {
        std::printf("%-22s %11.1f %6.1f%%\n", names[k], parts[k], 100 * parts[k] / token);
        rest -= parts[k];
    }
    std::printf("%-22s %11.1f %6.1f%%\n", "attention and the rest", rest, 100 * rest / token);
    std::printf("%-22s %11.1f\n", "the whole token", token);
}
