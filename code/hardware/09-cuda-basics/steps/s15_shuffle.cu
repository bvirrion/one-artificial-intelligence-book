// The block sum with warp shuffles: each warp adds its 32 values register to register with
// __shfl_down_sync, lane 0 of each warp leaves one sum in shared memory, and the first warp
// adds those 8. Shared memory holds 8 floats instead of 256; one barrier instead of 9.
#define THREADS 256
#define FULL 0xffffffffu

__device__ float warp_sum(float v) {
    for (int d = 16; d > 0; d /= 2) {
        v += __shfl_down_sync(FULL, v, d);   // lane l gets lane l + d's v
    }
    return v;                                // lane 0 holds the warp's sum
}

__global__ void block_sum_shfl(int n, const float* x, float* partial) {
    __shared__ float warp_sums[THREADS / 32];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int i = blockIdx.x * THREADS + tid;
    float v = warp_sum((i < n) ? x[i] : 0.0f);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = warp_sum((lane < THREADS / 32) ? warp_sums[lane] : 0.0f);
        if (lane == 0) partial[blockIdx.x] = v;
    }
}
