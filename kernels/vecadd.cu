// M2 proof kernel: out[i] = in[i] * scale + addend.
// Deliberately trivial. Its only job is to prove that a committed .ptx file
// loads through cudarc and that our launch plumbing is correct.

extern "C" __global__ void vecadd_scale(
    const float* __restrict__ in,
    float* __restrict__ out,
    unsigned int n,
    float scale,
    float addend)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    out[i] = in[i] * scale + addend;
}
