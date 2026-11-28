// s10 with the barrier moved inside the branch, "to spare the idle threads a wait":
// only threads with tid < s reach it. nvcc accepts it; at run time it is undefined.
#define THREADS 256

__global__ void block_sum(int n, const float* x, float* partial) {
    __shared__ float buf[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * THREADS + tid;
    buf[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s /= 2) {
        if (tid < s) {
            buf[tid] += buf[tid + s];
            __syncthreads();
        }
    }
    if (tid == 0) {
        partial[blockIdx.x] = buf[0];
    }
}
