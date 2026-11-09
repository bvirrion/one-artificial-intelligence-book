// The model of lab/gpt.py, one token at a time with a KV cache, from the file of lab/export.py: no library.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<float>;
struct Norm { Vec gain, bias; };
struct Block { Norm norm1, norm2; Vec query, key, value, out, ff1, ff1_bias, ff2, ff2_bias; };
struct Model {
    int vocab = 0, d = 0, heads = 0, layers = 0, block_size = 0, ff = 0;
    Vec token, position, head;
    std::vector<Block> blocks;
    Norm norm;
    std::string sha256;  // in hex, from the file's last 32 bytes
};

struct Reader {  // reads exactly the bytes asked for, or throws: a short file is an error, never zeros
    FILE* file;
    std::string path;
    void bytes(void* out, size_t n) {
        if (std::fread(out, 1, n, file) != n) throw std::runtime_error(path + ": short read, the file is truncated");
    }
    Vec floats(size_t n) {
        Vec x(n);
        bytes(x.data(), 4 * n);  // little-endian float32, as x86 and ARM hold them
        return x;
    }
};

inline Model load(const std::string& path, const std::string& expect = "") {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error(path + ": cannot open");
    Reader r{file, path};
    char magic[6];
    r.bytes(magic, 6);
    if (std::memcmp(magic, "OAIW1\n", 6) != 0) throw std::runtime_error(path + ": not an OAIW1 file");
    int32_t h[6];
    r.bytes(h, sizeof h);
    Model m;
    m.vocab = h[0], m.d = h[1], m.heads = h[2], m.layers = h[3], m.block_size = h[4], m.ff = h[5] * h[1];
    size_t d = m.d, ff = m.ff;
    m.token = r.floats(m.vocab * d);
    m.position = r.floats(m.block_size * d);
    m.blocks.resize(m.layers);
    for (Block& b : m.blocks) {  // the order of lab.export.order
        b.norm1 = {r.floats(d), r.floats(d)};
        b.query = r.floats(d * d), b.key = r.floats(d * d), b.value = r.floats(d * d), b.out = r.floats(d * d);
        b.norm2 = {r.floats(d), r.floats(d)};
        b.ff1 = r.floats(ff * d), b.ff1_bias = r.floats(ff), b.ff2 = r.floats(d * ff), b.ff2_bias = r.floats(d);
    }
    m.norm = {r.floats(d), r.floats(d)};
    m.head = r.floats(m.vocab * d);
    unsigned char digest[32];
    r.bytes(digest, 32);
    bool longer = std::fgetc(file) != EOF;
    std::fclose(file);
    if (longer) throw std::runtime_error(path + ": longer than its header says");
    for (unsigned char c : digest) m.sha256 += "0123456789abcdef"[c >> 4], m.sha256 += "0123456789abcdef"[c & 15];
    if (!expect.empty() && m.sha256.compare(0, expect.size(), expect) != 0)
        throw std::runtime_error(path + ": digest " + m.sha256.substr(0, 12) + ", expected " + expect + ": stale");
    return m;
}

// y = W x, W of rows x cols in row-major order: one dot product per row.
inline void matvec(const Vec& W, const float* x, float* y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        const float* w = &W[size_t(i) * cols];
        float sum = 0;
        for (int j = 0; j < cols; j++) sum += w[j] * x[j];
        y[i] = sum;
    }
}

inline void layer_norm(const Norm& n, const float* x, float* y, int d) {
    float mean = 0, var = 0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    float inv = 1.0f / std::sqrt(var / d + 1e-5f);
    for (int i = 0; i < d; i++) y[i] = (x[i] - mean) * inv * n.gain[i] + n.bias[i];
}

struct Cache {  // every position's keys and values, per block: layers x block_size x d, allocated once
    int position = 0;
    Vec keys, values;
    explicit Cache(const Model& m) : keys(size_t(m.layers) * m.block_size * m.d), values(keys.size()) {}
};

// One token at the cache's position: its logits, and the cache one position longer.
inline void step(const Model& m, Cache& c, int id, float* logits) {
    int d = m.d, dh = d / m.heads, t = c.position;
    if (t >= m.block_size) throw std::runtime_error("the cache is full");
    Vec x(d), a(d), q(d), mixed(d), o(d), hidden(m.ff), w(t + 1);
    for (int i = 0; i < d; i++) x[i] = m.token[size_t(id) * d + i] + m.position[size_t(t) * d + i];
    for (int l = 0; l < m.layers; l++) {
        const Block& b = m.blocks[l];
        float* K = &c.keys[size_t(l) * m.block_size * d];
        float* V = &c.values[size_t(l) * m.block_size * d];
        layer_norm(b.norm1, x.data(), a.data(), d);
        matvec(b.query, a.data(), q.data(), d, d);
        matvec(b.key, a.data(), K + size_t(t) * d, d, d);
        matvec(b.value, a.data(), V + size_t(t) * d, d, d);
        for (int h = 0; h < m.heads; h++) {  // head h attends to positions 0 to t
            float top = -INFINITY, total = 0;
            for (int p = 0; p <= t; p++) {
                float s = 0;
                for (int j = h * dh; j < (h + 1) * dh; j++) s += q[j] * K[size_t(p) * d + j];
                w[p] = s / std::sqrt(float(dh));
                top = std::max(top, w[p]);
            }
            for (int p = 0; p <= t; p++) total += w[p] = std::exp(w[p] - top);
            for (int j = h * dh; j < (h + 1) * dh; j++) mixed[j] = 0;
            for (int p = 0; p <= t; p++)
                for (int j = h * dh; j < (h + 1) * dh; j++) mixed[j] += w[p] / total * V[size_t(p) * d + j];
        }
        matvec(b.out, mixed.data(), o.data(), d, d);
        for (int i = 0; i < d; i++) x[i] += o[i];
        layer_norm(b.norm2, x.data(), a.data(), d);
        matvec(b.ff1, a.data(), hidden.data(), m.ff, d);
        for (int i = 0; i < m.ff; i++) {  // the exact GELU, torch's default
            float u = hidden[i] + b.ff1_bias[i];
            hidden[i] = 0.5f * u * (1.0f + std::erf(u * 0.70710678f));
        }
        matvec(b.ff2, hidden.data(), o.data(), d, m.ff);
        for (int i = 0; i < d; i++) x[i] += o[i] + b.ff2_bias[i];
    }
    layer_norm(m.norm, x.data(), a.data(), d);
    matvec(m.head, a.data(), logits, m.vocab, d);
    c.position = t + 1;
}

#ifndef OAI_NO_MAIN
// forward [weights] [logits file] [expected digest]: greedy from the prompt of s01 to the end of the block.
// With OAI_TIME set, also the best of five runs in ms per token.
int main(int argc, char** argv) {
    std::vector<int> ids = {330, 428, 291, 259, 262, 109, 403, 434};  // "The cell is the smallest"
    try {
        Model m = load(argc > 1 ? argv[1] : "../../../.lab-cache/engine/base.oaiw", argc > 3 ? argv[3] : "");
        FILE* dump = argc > 2 ? std::fopen(argv[2], "wb") : nullptr;  // every step's logits, for a parity test
        double best = 1e30;
        for (int run = 0; run < (std::getenv("OAI_TIME") ? 5 : 1); run++) {
            Cache c(m);
            Vec logits(m.vocab);
            ids.resize(8);
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < m.block_size; i++) {
                step(m, c, ids[i], logits.data());
                if (dump && run == 0) std::fwrite(logits.data(), 4, m.vocab, dump);
                if (i + 1 == int(ids.size()) && i + 1 < m.block_size)  // the next token, never a chat id
                    ids.push_back(std::max_element(logits.begin(), logits.begin() + 512) - logits.begin());
            }
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                                      .count() / m.block_size);
        }
        if (dump) std::fclose(dump);
        std::printf("%zu tokens, %zu generated; the first and last 6:", ids.size(), ids.size() - 8);
        for (size_t i : {8, 9, 10, 11, 12, 13, 122, 123, 124, 125, 126, 127}) std::printf(" %d", ids[i]);
        std::printf("\n");
        if (std::getenv("OAI_TIME")) std::printf("%.4f ms per token\n", best);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
#endif
