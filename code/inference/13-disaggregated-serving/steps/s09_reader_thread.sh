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
#include <thread>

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

int small_buffers(int fd) {  // 64 KiB each way, as a server with many connections keeps them
    int size = 64 << 10;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &size, sizeof size);
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof size);
    return fd;
}

void prefill(const Model& m, int port, const std::vector<int>& prompt) {
    int fd = connect_to(port, small_buffers(socket(AF_INET, SOCK_STREAM, 0)));
    size_t returned[2];
    std::thread reader([&] {  // the KV of each finished request, to cache, as it comes
        for (int r = 0; r < 2; r++) {
            Cache c(m);
            int32_t head[2];
            get(fd, head, sizeof head);
            returned[r] = move_kv(m, c, fd, head[0], false);
        }
    });
    for (int r = 0; r < 2; r++) {  // two requests, each sent as soon as it is prefilled
        Cache c(m);
        Vec logits(m.vocab);
        for (int id : prompt) step(m, c, id, logits.data());
        int32_t head[2] = {c.position, greedy(logits)};
        put(fd, head, sizeof head);
        size_t bytes = sizeof head + move_kv(m, c, fd, head[0], true);
        std::printf("prefill: request %d sent %zu bytes\n", r, bytes);
        std::fflush(stdout);
    }
    reader.join();
    for (int r = 0; r < 2; r++)
        std::printf("prefill: request %d came back with %zu bytes\n", r, returned[r]);
    close(fd);
}

void decode(const Model& m, int port, int count) {
    int fd = accept_on(port, small_buffers(socket(AF_INET, SOCK_STREAM, 0)));
    for (int r = 0; r < 2; r++) {
        int32_t head[2];
        get(fd, head, sizeof head);
        Cache c(m);
        move_kv(m, c, fd, head[0], false);
        c.position = head[0];
        Vec logits(m.vocab);
        for (int token = head[1], k = 1; k < count; k++) {
            step(m, c, token, logits.data());
            token = greedy(logits);
        }
        int32_t back[2] = {c.position, 0};  // prompt and output: the next prefix
        put(fd, back, sizeof back);
        move_kv(m, c, fd, c.position, true);
        std::printf("decode: request %d done and sent back\n", r);
    }
    close(fd);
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
PROMPT=$(seq 300 399)  # 100 tokens: 409,608 bytes of keys and values
timeout 10 "$ENGINE/split" decode "$ENGINE/base.oaiw" 30132 16 > "$ENGINE/decode.txt" &
DECODE=$!
trap 'kill "$DECODE" 2> /dev/null || true' EXIT
timeout 10 "$ENGINE/split" prefill "$ENGINE/base.oaiw" 30132 $PROMPT || echo "prefill: exit $?"
wait "$DECODE" || echo "decode: exit $?"
cat "$ENGINE/decode.txt"
