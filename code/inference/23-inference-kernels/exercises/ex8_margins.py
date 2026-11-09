"""Exercise 23.8: along each of step 12's 120 exact continuations, run both GELUs side by side and count the positions
where the tanh form could change the greedy token: the top two logits can swap only if their gap is under twice the
largest change of a logit at that position. Built from step 12's source with a new main."""
from common import build, run, step

source = step("s12_margin.cpp")
MAIN = r"""int main() {
    Model m = load("../../../.lab-cache/engine/base.oaiw");
    std::vector<int> text = greedy(m, {330, 428, 291, 259, 262, 109, 403, 434});
    long positions = 0, risky = 0, flips = 0;
    int prompts = 0;
    for (int p = 0; p < 120; p++) {
        tanh_gelu = false;
        std::vector<int> exact = greedy(m, std::vector<int>(text.begin() + p, text.begin() + p + 8));
        Cache ce(m), ca(m);
        Vec le(m.vocab), la(m.vocab);
        bool any = false;
        for (int i = 0; i + 1 < m.block_size; i++) {
            tanh_gelu = false, step(m, ce, exact[i], le.data());
            tanh_gelu = true, step(m, ca, exact[i], la.data());
            if (i < 7) continue;  // still in the prompt
            float change = 0;
            for (int v = 0; v < 512; v++) change = std::max(change, std::abs(le[v] - la[v]));
            std::vector<float> top(le.begin(), le.begin() + 512);
            std::partial_sort(top.begin(), top.begin() + 2, top.end(), std::greater<float>());
            positions++;
            if (top[0] - top[1] < 2 * change) risky++, any = true;
            flips += std::max_element(le.begin(), le.begin() + 512) - le.begin()
                     != std::max_element(la.begin(), la.begin() + 512) - la.begin();
        }
        prompts += any;
    }
    std::printf("%ld positions, %ld at risk in %d prompts, %ld where the greedy token flips\n", positions, risky,
                prompts, flips);
}
"""
source = source[: source.index("int main() {")] + MAIN
print(run(build(source, "ex8")), end="")
