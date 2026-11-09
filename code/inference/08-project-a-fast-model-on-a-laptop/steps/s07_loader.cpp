// The model file of lab/export.py, read with no library: header, float32 arrays in a fixed order, sha256 last.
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

int main(int argc, char** argv) {
    try {
        Model m = load(argc > 1 ? argv[1] : "../../../.lab-cache/engine/base.oaiw");
        std::printf("vocab %d, d %d, heads %d, layers %d, block %d, feed-forward %d\n", m.vocab, m.d, m.heads,
                    m.layers, m.block_size, m.ff);
        std::printf("digest %s\n", m.sha256.substr(0, 12).c_str());
        std::printf("token 0, first values: %.6f %.6f %.6f\n", m.token[0], m.token[1], m.token[2]);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
