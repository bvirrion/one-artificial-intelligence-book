// A small FlashAttention forward kernel in CUDA, one thread per query row: the thread keeps its
// row of Q, its accumulator, m and l in registers; the block stages tiles of BC keys and values
// in shared memory and every thread streams through them with the online softmax.
// Compiled for compute capability 8.0, never run here.
#include <cmath>

constexpr int BC = 32;      // keys per tile
constexpr int D = 64;       // head dimension

__global__ void flash_fwd(const float* q, const float* k, const float* v, float* o, int T) {
    __shared__ float ks[BC][D], vs[BC][D];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float qr[D], acc[D], m = -INFINITY, l = 0.0f;
    for (int c = 0; c < D; ++c) {
        qr[c] = row < T ? q[row * D + c] * rsqrtf(float(D)) : 0.0f;
        acc[c] = 0.0f;
    }
    for (int j0 = 0; j0 < T; j0 += BC) {
        for (int x = threadIdx.x; x < BC * D; x += blockDim.x) {   // the block loads a tile
            int r = j0 + x / D;
            ks[x / D][x % D] = r < T ? k[r * D + x % D] : 0.0f;
            vs[x / D][x % D] = r < T ? v[r * D + x % D] : 0.0f;
        }
        __syncthreads();
        for (int j = 0; j < BC && j0 + j < T; ++j) {
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += qr[c] * ks[j][c];
            float m_new = fmaxf(m, s), a = __expf(m - m_new), p = __expf(s - m_new);
            l = l * a + p;
            for (int c = 0; c < D; ++c) acc[c] = acc[c] * a + p * vs[j][c];
            m = m_new;
        }
        __syncthreads();
    }
    if (row < T)
        for (int c = 0; c < D; ++c) o[row * D + c] = acc[c] / l;
}
