// Load BASE under limits on the process's data, as a phone limits an app, and report.
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <fstream>
#include <new>

#include "../../../lab/engine/forward.hpp"  // chapter 8's model and loader

double status_mib(const std::string& field) {  // a line of /proc/self/status, in MiB
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);)
        if (line.rfind(field + ":", 0) == 0)
            return std::stod(line.substr(field.size() + 1)) / 1024;
    return -1;
}

void run(const char* path, long mib) {  // load, generate 16 tokens, report
    rlimit limit{rlim_t(mib) << 20, RLIM_INFINITY};
    setrlimit(RLIMIT_DATA, &limit);  // heap and private writable memory, at most mib
    try {
        Model m = load(path);
        Cache c(m);
        Vec logits(m.vocab);
        for (int i = 0; i < 16; i++) step(m, c, 330, logits.data());
        double anon = status_mib("RssAnon");
        std::printf("limit %2ld MiB: loaded, 16 tokens; anonymous %.1f MiB\n", mib, anon);
    } catch (const std::bad_alloc&) {
        std::printf("limit %2ld MiB: std::bad_alloc, the model did not load\n", mib);
    }
}

int main() {
    for (long mib : {16, 8, 5, 4}) {
        std::fflush(stdout);
        if (fork() == 0) {  // a fresh process for each limit
            run("../../../.lab-cache/engine/base.oaiw", mib);
            std::fflush(stdout);
            _exit(0);
        }
        wait(nullptr);
    }
}
