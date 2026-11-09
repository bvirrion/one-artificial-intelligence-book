// Chapter 8's model, its weights read into memory or mapped from the file, and measured.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<float>;
struct Span {  // floats that live elsewhere: in a buffer the model owns, or in a mapped file
    const float* p = nullptr;
    const float& operator[](size_t i) const { return p[i]; }
};
struct Norm { Span gain, bias; };
struct Block {
    Norm norm1, norm2;
    Span query, key, value, out, ff1, ff1_bias, ff2, ff2_bias;
};
struct Model {
    int vocab = 0, d = 0, heads = 0, layers = 0, block_size = 0, ff = 0;
    Span token, position, head;
    std::vector<char> owned;  // the file's bytes when read; empty when mapped
    std::vector<Block> blocks;
    Norm norm;
    std::string sha256;  // in hex, from the file's last 32 bytes
};

struct Reader {  // walks the file's bytes in memory; a short file is an error, never zeros
    const char *at, *end;
    std::string path;
    void bytes(void* out, size_t n) {
        if (size_t(end - at) < n) throw std::runtime_error(path + ": truncated");
        std::memcpy(out, at, n), at += n;
    }
    Span floats(size_t n) {  // no copy: a pointer into the bytes, which must be aligned
        if (size_t(end - at) < 4 * n) throw std::runtime_error(path + ": truncated");
        Span s{reinterpret_cast<const float*>(at)};
        at += 4 * n;
        return s;
    }
};

inline Model load(const std::string& path, bool map, const std::string& expect = "") {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error(path + ": cannot open");
    struct stat st;
    fstat(fd, &st);
    size_t size = st.st_size;
    Model m;
    const char* bytes;
    if (map) {  // nothing read yet: the kernel reads a page when a step first touches it
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error(path + ": cannot map");
        bytes = static_cast<const char*>(p);
    } else {  // every byte read now, into memory the process owns
        m.owned.resize(size);
        if (read(fd, m.owned.data(), size) != ssize_t(size)) throw std::runtime_error(path);
        bytes = m.owned.data();
    }
    close(fd);
    Reader r{bytes, bytes + size, path};
    char magic[6];
    r.bytes(magic, 6);
    if (std::memcmp(magic, "OAIW1\n", 6) != 0) throw std::runtime_error(path + ": not an OAIW1 file");
    int32_t h[6];
    r.bytes(h, sizeof h);
    r.at += 2;  // s02's padding: the arrays start at byte 32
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
    bool longer = r.at != r.end;
    if (longer) throw std::runtime_error(path + ": longer than its header says");
    for (unsigned char c : digest) m.sha256 += "0123456789abcdef"[c >> 4], m.sha256 += "0123456789abcdef"[c & 15];
    if (!expect.empty() && m.sha256.compare(0, expect.size(), expect) != 0)
        throw std::runtime_error(path + ": digest " + m.sha256.substr(0, 12) + ", expected " + expect + ": stale");
    return m;
}

// y = W x, W of rows x cols in row-major order: one dot product per row.
inline void matvec(const Span& W, const float* x, float* y, int rows, int cols) {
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

double status_mib(const std::string& field) {  // a line of /proc/self/status, in MiB
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);)
        if (line.rfind(field + ":", 0) == 0)
            return std::stod(line.substr(field.size() + 1)) / 1024;
    return -1;
}

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void row(const std::string& name, bool map, bool cold) {
    std::string path = "../../../.lab-cache/engine/inf22-" + name + ".oaiw";
    if (cold) {  // drop the file from the page cache: the next read goes to the disk
        int fd = open(path.c_str(), O_RDONLY);
        fsync(fd), posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
    }
    auto start = Clock::now();
    Model m = load(path, map);
    double loaded = ms(start), anon = status_mib("RssAnon"), file = status_mib("RssFile");
    Cache c(m);
    Vec logits(m.vocab);
    start = Clock::now();
    step(m, c, 330, logits.data());  // the first token touches every weight once
    double first = ms(start);
    start = Clock::now();
    for (int i = 0; i < 31; i++) step(m, c, 330, logits.data());
    std::printf("%-8s %-4s %-4s %7.2f %8.2f %8.2f %7.1f %5.1f %7.1f %5.1f\n", name.c_str(),
                map ? "map" : "read", cold ? "cold" : "warm", loaded, first, ms(start) / 31,
                anon, file, status_mib("RssAnon"), status_mib("RssFile"));
}

int main() {
    std::printf("                     load    first    next   after load    after 32\n");
    std::printf("model    how  page   (ms)    token   token   anon  file    anon  file\n");
    for (std::string name : {"base", "width512"})
        for (bool map : {false, true})
            for (bool cold : {false, true}) {
                std::fflush(stdout);
                if (fork() == 0) row(name, map, cold), std::fflush(stdout), _exit(0);
                wait(nullptr);
            }
}
