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

void prefill(const Model& m, int port, const std::vector<int>& prompt) {
    Cache c(m);
    Vec logits(m.vocab);
    for (int id : prompt) step(m, c, id, logits.data());
    int32_t head[2] = {c.position, greedy(logits)};  // where decoding starts; the first token
    int fd = connect_to(port, socket(AF_INET, SOCK_STREAM, 0)), on = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);  // small writes leave at once
    put(fd, head, sizeof head);
    size_t bytes = sizeof head + move_kv(m, c, fd, head[0], true);
    close(fd);
    std::printf("prefill: %d prompt tokens, first token %d, sent %zu bytes\n", head[0],
                head[1], bytes);
}

void decode(const Model& m, int port, int count) {
    int fd = accept_on(port, socket(AF_INET, SOCK_STREAM, 0));
    int32_t head[2];
    get(fd, head, sizeof head);
    Cache c(m);
    size_t bytes = sizeof head + move_kv(m, c, fd, head[0], false);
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
    for (size_t i = 0; i < out.size(); i++) std::printf(" %d", out[i]);  // all decode holds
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
PROMPT="330 428 291 259 262 109 403 434"
timeout 60 "$ENGINE/split" decode "$ENGINE/base.oaiw" 30130 16 > "$ENGINE/decode.txt" &
DECODE=$!
trap 'kill "$DECODE" 2> /dev/null || true' EXIT
timeout 60 "$ENGINE/split" prefill "$ENGINE/base.oaiw" 30130 $PROMPT > "$ENGINE/prefill.txt"
cat "$ENGINE/prefill.txt"
wait "$DECODE"
cat "$ENGINE/decode.txt"
python - "$ENGINE" $PROMPT <<'PY'
import sys

import torch
from lab.base_model import base_model
from lab.kv import generate_cached

model, tok = base_model()
prompt = [int(i) for i in sys.argv[2:]]
engine = sys.argv[1]
first = int(open(f"{engine}/prefill.txt").read().split("first token ")[1].split(",")[0])
rest = [int(i) for i in open(f"{engine}/decode.txt").read().split("tokens")[1].split()]
stream = [first] + rest  # what the client receives: from prefill, then from decode
alone = generate_cached(model, torch.tensor([prompt]), 16, temperature=0)[0, len(prompt):]
print(f"the client's {len(stream)} tokens equal one process's 16: {stream == alone.tolist()}")
print(f"text: {tok.decode(stream)!r}")
PY
