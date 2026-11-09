// The worker of a small serving engine: slots, KV blocks, a prefix cache and a line protocol.
#include "../../../lab/engine/forward.hpp"  // the model, printed in chapter 8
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
    std::vector<int> ids, table;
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

int self_test() {  // three prompts in one step, then ten steps of three rows: as alone?
    Model m = tiny();
    Pool kv(m, 12);
    std::vector<Seq> seqs(3);
    std::vector<Row> rows;
    for (int i = 0; i < 3; i++) {
        Seq& s = seqs[i];
        for (int j = 0; j < 8 * i + 5; j++) s.ids.push_back((7 * j + i) % 64);
        s.prompt = s.ids.size(), s.table = {kv.take(), kv.take(), kv.take(), kv.take()};
        for (int p = 0; p < s.prompt; p++)
            rows.push_back({&s, p, s.ids[p], p == s.prompt - 1});
    }
    Vec logits;
    for (int t = 0; t < 10; t++) {
        step(m, kv, rows, logits);
        rows.clear();
        for (int i = 0; i < 3; i++) {
            seqs[i].ids.push_back(pick(&logits[i * m.vocab], m.vocab));
            rows.push_back({&seqs[i], int(seqs[i].ids.size()) - 1, seqs[i].ids.back(), true});
        }
    }
    bool same = true;
    for (Seq& s : seqs)
        same &= s.ids == alone(m, {s.ids.begin(), s.ids.begin() + s.prompt}, 10);
    std::printf("prompts of 5, 13 and 21 tokens in one step, then 10 steps of 3 rows: "
                "equal to one at a time: %s\n", same ? "yes" : "no");
    return same ? 0 : 1;
}

int main() { return self_test(); }
