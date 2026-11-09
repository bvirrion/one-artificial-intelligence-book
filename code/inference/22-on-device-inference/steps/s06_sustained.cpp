// BASE generating without a pause on one core for 60 s: tokens a second, 5 s at a time.
#include <filesystem>

#include "../../../lab/engine/forward.hpp"  // chapter 8's model and loader

int main() {
    Model m = load("../../../.lab-cache/engine/base.oaiw");
    Vec logits(m.vocab);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now(), window = start;
    long tokens = 0, total = 0;
    std::printf("seconds  tokens a second\n");
    for (int w = 1; w <= 12;) {
        Cache c(m);  // a new sequence each block: a token's cost depends on its position
        for (int i = 0; i < m.block_size; i++) step(m, c, 330, logits.data());
        tokens += m.block_size;
        double s = std::chrono::duration<double>(Clock::now() - window).count();
        if (s >= 5) {
            std::printf("%3d-%-3d %10.0f\n", 5 * (w - 1), 5 * w, tokens / s);
            total += tokens, tokens = 0, window = Clock::now(), w++;
        }
    }
    double s = std::chrono::duration<double>(Clock::now() - start).count();
    std::printf("all 60  %10.0f\n", total / s);
    int zones = 0, devices = 0;  // what the system says about its temperature
    for (auto& e : std::filesystem::directory_iterator("/sys/class/thermal")) {
        std::string name = e.path().filename();
        zones += name.rfind("thermal_zone", 0) == 0;
        devices += name.rfind("cooling_device", 0) == 0;
    }
    std::printf("thermal zones %d, cooling devices %d\n", zones, devices);
}
