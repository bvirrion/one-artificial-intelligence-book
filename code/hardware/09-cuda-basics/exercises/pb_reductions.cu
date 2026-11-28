// The weekend problem's block sums, compiled together so ptxas reports each: interleaved
// addressing, first with the active threads tid % 2s == 0 (modulo), then with thread tid
// working on element 2 s tid (strided); sequential addressing (s10); warp shuffles (s15).
#define THREADS 256
#define FULL 0xffffffffu

__global__ void modulo(int n, const float* x, float* partial) {
    __shared__ float buf[THREADS];
    int tid = threadIdx.x, i = blockIdx.x * THREADS + tid;
    buf[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = 1; s < THREADS; s *= 2) {
        if (tid % (2 * s) == 0) buf[tid] += buf[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = buf[0];
}

__global__ void strided(int n, const float* x, float* partial) {
    __shared__ float buf[THREADS];
    int tid = threadIdx.x, i = blockIdx.x * THREADS + tid;
    buf[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = 1; s < THREADS; s *= 2) {
        int k = 2 * s * tid;
        if (k < THREADS) buf[k] += buf[k + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = buf[0];
}

__global__ void sequential(int n, const float* x, float* partial) {
    __shared__ float buf[THREADS];
    int tid = threadIdx.x, i = blockIdx.x * THREADS + tid;
    buf[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s /= 2) {
        if (tid < s) buf[tid] += buf[tid + s];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = buf[0];
}

__device__ float warp_sum(float v) {
    for (int d = 16; d > 0; d /= 2) v += __shfl_down_sync(FULL, v, d);
    return v;
}

__global__ void shuffles(int n, const float* x, float* partial) {
    __shared__ float warp_sums[THREADS / 32];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, i = blockIdx.x * THREADS + tid;
    float v = warp_sum((i < n) ? x[i] : 0.0f);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = warp_sum((lane < THREADS / 32) ? warp_sums[lane] : 0.0f);
        if (lane == 0) partial[blockIdx.x] = v;
    }
}
