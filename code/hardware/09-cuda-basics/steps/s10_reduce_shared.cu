// A block sum: each block of 256 threads adds its 256 elements in shared memory, halving
// the number of active threads at each step, and writes one partial sum. __syncthreads()
// between the steps makes every thread's write visible before any thread reads it.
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
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial[blockIdx.x] = buf[0];
    }
}
