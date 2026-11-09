# Prefill and decode as two processes joined by a TCP socket: the prompt's KV crosses it.
set -e
ENGINE=../../../.lab-cache/engine
python -m lab.export --tier base > /dev/null
cat > "$ENGINE/split.cpp" <<'CPP'
#include "forward.hpp"
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

void put(int fd, const void* p, size_t n) {  // all n bytes, or throw
    for (auto* c = static_cast<const char*>(p); n > 0; ) {
        ssize_t k = send(fd, c, n, MSG_NOSIGNAL);
        if (k <= 0) throw std::runtime_error("send failed");
        c += k, n -= k;
    }
}
void get(int fd, void* p, size_t n) {
    for (auto* c = static_cast<char*>(p); n > 0; ) {
        ssize_t k = recv(fd, c, n, 0);
        if (k <= 0) throw std::runtime_error("the connection closed early");
        c += k, n -= k;
    }
}
sockaddr_in local(int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
}
int greedy(const Vec& logits) {  // ids 512 to 527 are the chat tokens: never written
    return int(std::max_element(logits.begin(), logits.begin() + 512) - logits.begin());
}
size_t move_kv(const Model& m, Cache& c, int fd, int n, bool out) {  // positions 0 to n - 1
    size_t bytes = 0, span = 4 * size_t(n) * m.d;
    for (int l = 0; l < m.layers; l++)
        for (Vec* v : {&c.keys, &c.values}) {  // the keys of layer l, then its values
            float* at = v->data() + size_t(l) * m.block_size * m.d;
            out ? put(fd, at, span) : get(fd, at, span);
            bytes += span;
        }
    return bytes;
}
int connect_to(int port, int fd) {
    sockaddr_in a = local(port);
    for (int tries = 0; connect(fd, (sockaddr*)&a, sizeof a) != 0; tries++) {
        if (tries == 300) throw std::runtime_error("nobody on port " + std::to_string(port));
        usleep(10000);  // the decode worker may not listen yet
    }
    return fd;
}
int accept_on(int port, int server) {
    int on = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    sockaddr_in a = local(port);
    if (bind(server, (sockaddr*)&a, sizeof a) != 0 || listen(server, 1) != 0)
        throw std::runtime_error("cannot listen on port " + std::to_string(port));
    int fd = accept(server, nullptr, nullptr);
    close(server);
    return fd;
}

constexpr int RUNS = 21;  // sends of the same keys and values, each timed until acknowledged

void prefill(const Model& m, int port, const std::vector<int>& prompt) {
    using clock = std::chrono::steady_clock;
    Cache c(m);
    Vec logits(m.vocab);
    auto start = clock::now();
    for (int id : prompt) step(m, c, id, logits.data());
    double compute = std::chrono::duration<double>(clock::now() - start).count();
    int32_t head[2] = {c.position, greedy(logits)};  // where decoding starts; the first token
    int fd = connect_to(port, socket(AF_INET, SOCK_STREAM, 0)), on = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);  // small writes leave at once
    std::vector<double> times;
    size_t bytes = 0;
    for (int r = 0; r < RUNS; r++) {
        auto sent = clock::now();
        put(fd, head, sizeof head);
        bytes = sizeof head + move_kv(m, c, fd, head[0], true);
        char ack;
        get(fd, &ack, 1);
        times.push_back(std::chrono::duration<double>(clock::now() - sent).count());
    }
    close(fd);
    std::sort(times.begin(), times.end());
    double move = times[RUNS / 2];
    std::printf("%6d %13.2f %13zu %13.3f %12.2f %%\n", head[0], 1000 * compute, bytes,
                1000 * move, 100 * move / (compute + move));
}

void decode(const Model& m, int port, int count) {
    int fd = accept_on(port, socket(AF_INET, SOCK_STREAM, 0));
    int32_t head[2];
    Cache c(m);
    size_t bytes = 0;
    for (int r = 0; r < RUNS; r++) {
        get(fd, head, sizeof head);
        bytes = sizeof head + move_kv(m, c, fd, head[0], false);
        put(fd, "", 1);  // the acknowledgement the sender times
    }
    c.position = head[0];
    close(fd);
    std::vector<int> out{head[1]};  // prefill has sent this first token to the client
    Vec logits(m.vocab);
    while (int(out.size()) < count) {
        step(m, c, out.back(), logits.data());
        out.push_back(greedy(logits));
    }
    std::printf("decode: received %zu bytes, cache at position %d\n", bytes, head[0]);
    std::printf("decode: tokens");
    for (size_t i = 1; i < out.size(); i++) std::printf(" %d", out[i]);
    std::printf("\n");
}

int main(int argc, char** argv) {  // prefill WEIGHTS PORT ID... or decode WEIGHTS PORT COUNT
    Model m = load(argv[2]);
    std::vector<int> args;
    for (int i = 4; i < argc; i++) args.push_back(std::atoi(argv[i]));
    if (std::string(argv[1]) == "prefill") prefill(m, std::atoi(argv[3]), args);
    else decode(m, std::atoi(argv[3]), args.at(0));
}
CPP
g++ -std=c++20 -O2 -Wall -Wextra -pthread -I ../../lab/engine -o "$ENGINE/split" \
    "$ENGINE/split.cpp"
echo "prompt  prefill (ms)  bytes sent  transfer (ms)  share of TTFT"
for N in 8 32 64 96 127; do
    timeout 60 "$ENGINE/split" decode "$ENGINE/base.oaiw" 30131 1 > /dev/null &
    DECODE=$!
    trap 'kill "$DECODE" 2> /dev/null || true' EXIT
    timeout 60 "$ENGINE/split" prefill "$ENGINE/base.oaiw" 30131 $(seq 300 $((299 + N)))
    wait "$DECODE"
done
