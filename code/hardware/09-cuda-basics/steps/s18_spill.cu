// A kernel that keeps 64 values per thread alive at once: acc[k] is computed for every k first,
// then multiplied by acc[63 - k]. Fully unrolled, the array lives in registers, if there are
// enough of them; ptxas reports how many it used and whether any value had to go to memory.
#define K 64

__global__ void pairs(int n, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc[K];
    float v = x[i];
#pragma unroll
    for (int k = 0; k < K; k++) {
        acc[k] = v;
        v = v * 0.999f + 1.0f;
    }
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K / 2; k++) {
        s += acc[k] * acc[K - 1 - k];
    }
    y[i] = s;
}
