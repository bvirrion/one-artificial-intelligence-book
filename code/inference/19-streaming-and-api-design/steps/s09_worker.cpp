// The worker of a small serving engine: slots, KV blocks, a prefix cache and a line protocol.
#include "forward.hpp"  // the model, printed in chapter 8
// The headers of the whole worker, sockets included:
#include <deque>
#include <map>
#include <sstream>
#include <unordered_map>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

constexpr int B = 16;        // positions per KV block, the block of lab.trace's prefix hashes
constexpr int BUDGET = 256;  // rows in one step at most: a long prompt takes several steps

struct Seq {  // one request: its tokens, and the KV block that holds each B positions
    long id = 0;
    int fd = -1, prompt = 0, output = 0, done = 0;  // done: positions already in the cache
    int cached = 0;  // prompt positions found in the prefix cache, for the usage line
    std::vector<int> ids, table;
    std::vector<uint64_t> hashes;  // the chained hash of each full block of its prompt
};
struct Row { Seq* seq; int position, token; bool last; };  // one token through one step

struct Pool {  // all keys and values, in blocks of B positions: block, layer, position, d
    int layers, d, total;
    Vec keys, values;
    std::vector<int> free, refs;
    Pool(const Model& m, int n)
        : layers(m.layers), d(m.d), total(n), keys(size_t(n) * m.layers * B * m.d),
          values(keys.size()), refs(n, 0) {
        for (int b = n - 1; b >= 0; b--) free.push_back(b);
    }
    float* at(Vec& kv, const Seq& s, int layer, int p) {
        return &kv[((size_t(s.table[p / B]) * layers + layer) * B + p % B) * d];
    }
    int take() { int b = free.back(); free.pop_back(); refs[b] = 1; return b; }
    void drop(int b) { if (--refs[b] == 0) free.push_back(b); }
};

// Y = X W^T for the n rows of X: each row of W is read once for all n, which is why we batch.
void matmul(const Vec& W, const Vec& X, Vec& Y, int n, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        const float* w = &W[size_t(i) * cols];
        for (int r = 0; r < n; r++) {
            const float* x = &X[size_t(r) * cols];
            float sum = 0;
            for (int j = 0; j < cols; j++) sum += w[j] * x[j];
            Y[size_t(r) * rows + i] = sum;
        }
    }
}

// One row's attention in layer l: each head over positions 0 to the row's, via its blocks.
void attend(const Model& m, Pool& kv, const Row& row, int l, const float* q, float* mixed,
            Vec& w) {
    int dh = m.d / m.heads;
    for (int h = 0; h < m.heads; h++) {
        float top = -INFINITY, total = 0;
        for (int p = 0; p <= row.position; p++) {
            const float* K = kv.at(kv.keys, *row.seq, l, p);
            float s = 0;
            for (int j = h * dh; j < (h + 1) * dh; j++) s += q[j] * K[j];
            w[p] = s / std::sqrt(float(dh));
            top = std::max(top, w[p]);
        }
        for (int p = 0; p <= row.position; p++) total += w[p] = std::exp(w[p] - top);
        for (int j = h * dh; j < (h + 1) * dh; j++) mixed[j] = 0;
        for (int p = 0; p <= row.position; p++) {
            const float* V = kv.at(kv.values, *row.seq, l, p);
            for (int j = h * dh; j < (h + 1) * dh; j++) mixed[j] += w[p] / total * V[j];
        }
    }
}

// One step over any rows: keys and values into the blocks, logits for the rows marked last.
void step(const Model& m, Pool& kv, const std::vector<Row>& rows, Vec& logits) {
    int n = rows.size(), d = m.d, ff = m.ff;
    Vec x(n * d), a(n * d), q(n * d), k(n * d), v(n * d), mixed(n * d), o(n * d);
    Vec hidden(n * ff);
    Vec w(m.block_size);
    for (int r = 0; r < n; r++) {  // each row's token embedding plus its position's
        const float* pos = &m.position[rows[r].position * d];
        const float* tok = &m.token[size_t(rows[r].token) * d];
        for (int i = 0; i < d; i++) x[r * d + i] = tok[i] + pos[i];
    }
    for (int l = 0; l < m.layers; l++) {
        const Block& b = m.blocks[l];
        for (int r = 0; r < n; r++) layer_norm(b.norm1, &x[r * d], &a[r * d], d);
        matmul(b.query, a, q, n, d, d), matmul(b.key, a, k, n, d, d);
        matmul(b.value, a, v, n, d, d);
        for (int r = 0; r < n; r++) {  // keys, values first: a prompt's rows see each other
            std::copy_n(&k[r * d], d, kv.at(kv.keys, *rows[r].seq, l, rows[r].position));
            std::copy_n(&v[r * d], d, kv.at(kv.values, *rows[r].seq, l, rows[r].position));
        }
        for (int r = 0; r < n; r++) attend(m, kv, rows[r], l, &q[r * d], &mixed[r * d], w);
        matmul(b.out, mixed, o, n, d, d);
        for (int i = 0; i < n * d; i++) x[i] += o[i];
        for (int r = 0; r < n; r++) layer_norm(b.norm2, &x[r * d], &a[r * d], d);
        matmul(b.ff1, a, hidden, n, ff, d);
        for (int i = 0; i < n * ff; i++) {  // the exact GELU, as in chapter 8
            float u = hidden[i] + b.ff1_bias[i % ff];
            hidden[i] = 0.5f * u * (1.0f + std::erf(u * 0.70710678f));
        }
        matmul(b.ff2, hidden, o, n, d, ff);
        for (int i = 0; i < n * d; i++) x[i] += o[i] + b.ff2_bias[i % d];
    }
    logits.clear();
    for (int r = 0; r < n; r++)
        if (rows[r].last) {
            logits.resize(logits.size() + m.vocab);
            layer_norm(m.norm, &x[r * d], &a[r * d], d);
            matvec(m.head, &a[r * d], &logits[logits.size() - m.vocab], m.vocab, d);
        }
}

int pick(const float* logits, int vocab) {  // greedy over the ids below 512: never a chat id
    return int(std::max_element(logits, logits + std::min(vocab, 512)) - logits);
}

uint64_t chain(uint64_t h, const int* ids) {  // FNV-1a over the previous hash and B ids
    for (int i = 0; i < B; i++) h = (h ^ uint64_t(ids[i])) * 1099511628211ull;
    return h;
}

struct Engine {  // the continuous loop: admit while slots and blocks allow, one step for all
    const Model& m;
    Pool kv;
    int slots;
    std::deque<Seq*> waiting;
    std::vector<Seq*> running;
    std::unordered_map<uint64_t, int> cached;  // a full block's chained hash -> its block
    long steps = 0, tokens = 0, hits = 0;
    double seconds = 0;  // inside step(): the compute
    Engine(const Model& model, int slots, int blocks)
        : m(model), kv(model, blocks), slots(slots) {}

    void flush() {  // hand back every block that only the cache still holds
        for (auto it = cached.begin(); it != cached.end();)
            if (kv.refs[it->second] == 1) kv.drop(it->second), it = cached.erase(it);
            else ++it;
    }
    bool admit(Seq* s) {  // every block it will need, now: none runs out half-way
        int need = (s->prompt + s->output + B - 1) / B, hit = 0;
        if (int(running.size()) >= slots) return false;
        if (int(kv.free.size()) < need) flush();
        if (int(kv.free.size()) < need) return false;
        uint64_t h = 14695981039346656037ull;
        for (int b = 0; b < s->prompt / B; b++)
            s->hashes.push_back(h = chain(h, &s->ids[b * B]));
        while (hit < int(s->hashes.size()) && cached.count(s->hashes[hit])) hit++;
        hit = std::min(hit, (s->prompt - 1) / B);  // one prompt token computed: its logits
        for (int b = 0; b < hit; b++)
            s->table.push_back(cached[s->hashes[b]]), kv.refs[s->table[b]]++;
        while (int(s->table.size()) < need) s->table.push_back(kv.take());
        s->done = s->cached = hit * B, hits += hit;
        running.push_back(s);
        return true;
    }
    template <class Emit> void iterate(Emit emit) {
        while (!waiting.empty() && admit(waiting.front())) waiting.pop_front();
        std::vector<Row> rows;
        for (Seq* s : running)  // a row for each request that decodes, first
            if (s->done >= s->prompt) rows.push_back({s, s->done, s->ids.back(), true});
        for (Seq* s : running)  // then prompt rows, up to the budget
            for (int p = s->done; p < s->prompt && int(rows.size()) < BUDGET; p++)
                rows.push_back({s, p, s->ids[p], p == s->prompt - 1});
        if (rows.empty()) return;
        auto start = std::chrono::steady_clock::now();
        Vec logits;
        step(m, kv, rows, logits);
        auto took = std::chrono::steady_clock::now() - start;
        seconds += std::chrono::duration<double>(took).count();
        steps++;
        int k = 0;
        for (const Row& r : rows) {
            Seq& s = *r.seq;
            s.done = r.position + 1;
            int b = r.position / B;  // a prompt block now full: the cache keeps it too
            if (s.done % B == 0 && b < int(s.hashes.size()) && !cached.count(s.hashes[b]))
                cached[s.hashes[b]] = s.table[b], kv.refs[s.table[b]]++;
            if (r.last)
                s.ids.push_back(pick(&logits[size_t(k++) * m.vocab], m.vocab)), emit(s);
        }
        tokens += k;
        for (size_t i = running.size(); i-- > 0;) {
            Seq* s = running[i];
            if (int(s->ids.size()) - s->prompt < s->output) continue;
            for (int b : s->table) kv.drop(b);
            running.erase(running.begin() + i);
            delete s;
        }
    }
};

Model tiny() {  // a made-up model for the self-test: small, from a fixed seed, no file
    Model m;
    m.vocab = 64, m.d = 32, m.heads = 2, m.layers = 2, m.block_size = 64, m.ff = 64;
    unsigned s = 1;
    auto fill = [&](size_t n) {
        Vec x(n);
        for (float& v : x)
            v = float((s = s * 1103515245u + 12345u) >> 16 & 32767) / 32768 - 0.5f;
        return x;
    };
    Norm one{Vec(32, 1.0f), Vec(32, 0.0f)};
    m.token = fill(2048), m.position = fill(2048), m.head = fill(2048), m.norm = one;
    m.blocks.resize(2);
    for (Block& b : m.blocks)
        b = {one, one, fill(1024), fill(1024), fill(1024), fill(1024),
             fill(2048), fill(64), fill(2048), fill(32)};
    return m;
}

// The reference: chapter 8's step, one token of one sequence at a time; n greedy tokens.
std::vector<int> alone(const Model& m, std::vector<int> ids, int n) {
    Cache c(m);
    Vec logits(m.vocab);
    for (int id : ids) step(m, c, id, logits.data());
    for (int i = 0; i < n; i++) {
        ids.push_back(pick(logits.data(), m.vocab));
        if (i < n - 1) step(m, c, ids.back(), logits.data());
    }
    return ids;
}

// Requests of the given prompt lengths into an engine, one more every third iteration:
// are their tokens those of alone()? Prompt i's token j is (7j + i) % 64, or j for a prefix.
bool through(const Model& m, std::vector<int> lengths, int prefix, Engine& e) {
    std::map<long, std::vector<int>> got, want;
    int n = lengths.size();
    for (int t = 0, i = 0; i < n || e.running.size() || e.waiting.size(); t++) {
        if (t % 3 == 0 && i < int(lengths.size())) {
            Seq* s = new Seq;
            s->id = i, s->prompt = lengths[i], s->output = 10;
            for (int j = 0; j < lengths[i]; j++)
                s->ids.push_back(j < prefix ? j : (7 * j + i) % 64);
            want[i] = alone(m, s->ids, 10), e.waiting.push_back(s), i++;
        }
        e.iterate([&](const Seq& s) { got[s.id] = s.ids; });
    }
    return got == want;
}

int self_test() {
    Model m = tiny();
    Engine e(m, 2, 12);
    bool loop = through(m, {5, 21, 1, 40, 9, 17}, 0, e);
    std::printf("6 requests through 2 slots and 12 blocks: tokens equal one at a time: %s; "
                "blocks free at the end: %zu of 12\n", loop ? "yes" : "no", e.kv.free.size());
    bool shared = through(m, {40, 36}, 32, e);
    std::printf("two prompts that share 32 tokens: %ld blocks from the cache; equal: %s\n",
                e.hits,
                shared ? "yes" : "no");
    bool all = through(m, {32}, 32, e);
    std::printf("a prompt whose blocks are all cached: equal: %s\n", all ? "yes" : "no");
    return loop && shared && all ? 0 : 1;
}

// The line protocol. In: "id output t1 ... tn", or "stats". Out: "id token" for each token,
// then "id end"; with stamps, a token's line also carries its monotonic send time (s).
int serve(const Model& m, int port, int slots, int blocks, bool stamps) {
    Engine e(m, slots, blocks);
    int lfd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{AF_INET, htons(port), {htonl(INADDR_LOOPBACK)}, {}};
    if (bind(lfd, (sockaddr*)&addr, sizeof addr) != 0) return std::perror("bind"), 1;
    listen(lfd, 64);
    std::printf("worker on port %d: model %.12s, %d slots, %d blocks\n", port,
                m.sha256.c_str(),
                slots, blocks);
    std::fflush(stdout);
    std::vector<pollfd> fds{{lfd, POLLIN, 0}};
    std::map<int, std::string> in;
    auto say = [](int fd, const std::string& s) {
        send(fd, s.data(), s.size(), MSG_NOSIGNAL);
    };
    auto usage = [](const Seq& s) {  // "id end prompt cached output": the tokens computed
        return std::to_string(s.id) + " end " + std::to_string(s.prompt) + " "
               + std::to_string(s.cached) + " " + std::to_string(s.ids.size() - s.prompt)
               + "\n";
    };
    auto cancel = [&](auto& queue, long id, int fd) {  // free its slot and blocks now
        for (auto it = queue.begin(); it != queue.end(); ++it)
            if ((*it)->id == id && (*it)->fd == fd) {  // a waiting one holds no block yet
                for (int b : (*it)->table) e.kv.drop(b);
                say(fd, usage(**it)), delete *it, queue.erase(it);
                return true;
            }
        return false;
    };
    auto emit = [&](const Seq& s) {
        std::string id = std::to_string(s.id);
        std::string line = id + " " + std::to_string(s.ids.back());
        auto now = std::chrono::steady_clock::now().time_since_epoch();
        if (stamps) line += " " + std::to_string(std::chrono::duration<double>(now).count());
        say(s.fd, line + "\n");
        if (int(s.ids.size()) - s.prompt == s.output) say(s.fd, usage(s));
    };
    char buf[65536];
    while (true) {
        poll(fds.data(), fds.size(), e.running.empty() ? -1 : 0);
        if (fds[0].revents & POLLIN) {
            int c = accept(lfd, nullptr, nullptr);
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            fds.push_back({c, POLLIN, 0});
        }
        for (size_t i = 1; i < fds.size(); i++) {
            int fd = fds[i].fd;
            ssize_t n = fds[i].revents ? recv(fd, buf, sizeof buf, 0) : -2;
            if (n == -2) continue;
            if (n <= 0) { close(fd), in.erase(fd), fds.erase(fds.begin() + i--); continue; }
            std::string& text = in[fd];
            text.append(buf, n);
            for (size_t nl; (nl = text.find('\n')) != text.npos; text.erase(0, nl + 1)) {
                std::istringstream line(text.substr(0, nl));
                std::string word;
                line >> word;
                if (word == "cancel") {  // "cancel id": the client has gone
                    long id;
                    if (line >> id && !cancel(e.running, id, fd)) cancel(e.waiting, id, fd);
                    continue;
                }
                if (word == "stats") {
                    char out[256];
                    std::snprintf(out, sizeof out,
                        "stats free %zu cached %zu total %d running %zu "
                        "waiting %zu steps %ld tokens %ld seconds %.6f hits %ld "
                        "model %.12s\n",
                        e.kv.free.size(), e.cached.size(), e.kv.total, e.running.size(),
                        e.waiting.size(), e.steps, e.tokens, e.seconds, e.hits,
                        m.sha256.c_str());
                    say(fd, out);
                    continue;
                }
                Seq* s = new Seq;
                s->id = std::stol(word), s->fd = fd, line >> s->output;
                for (int t; line >> t;) s->ids.push_back(t >= 0 && t < m.vocab ? t : -1);
                s->prompt = s->ids.size();
                bool fits = s->prompt > 0 && s->output > 0
                            && s->prompt + s->output <= m.block_size;
                if (fits && !std::count(s->ids.begin(), s->ids.end(), -1))
                    e.waiting.push_back(s);
                else say(fd, word + " error\n"), delete s;
            }
        }
        e.iterate(emit);
    }
}

int main(int argc, char** argv) {
    if (argc == 1) return self_test();
    Model m = load(argv[1]);
    int port = 0, slots = 16, blocks = 2048, stamps = 0;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string flag = argv[i];
        int& value = flag == "--port" ? port : flag == "--slots" ? slots
                   : flag == "--stamps" ? stamps : blocks;
        value = std::atoi(argv[i + 1]);
    }
    if (port == 0)
        return std::fprintf(stderr, "usage: worker weights --port N [--slots S] [--blocks N] "
                                    "[--stamps 1]\n"), 2;
    return serve(m, port, slots, blocks, stamps);
}
