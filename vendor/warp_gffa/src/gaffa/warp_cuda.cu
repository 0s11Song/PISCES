#include "gaffa/warp_cuda.h"

#include <cmath>
#include <stdexcept>
#include <limits>
#include <string>

namespace gaffa {
namespace {

__global__ void warp_batch_quadratic_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t nsamples,
    double accel_fact,
    int nseries)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= nsamples) {
        return;
    }

    double x = static_cast<double>(idx);
    int64_t src = llround(x + accel_fact * x * (x - static_cast<double>(nsamples)));
    bool valid = (src >= 0LL && src < nsamples);

    #pragma unroll 4
    for (int s = 0; s < nseries; ++s) {
        int64_t offset_out = static_cast<int64_t>(s) * nsamples + idx;
        int64_t offset_in = static_cast<int64_t>(s) * nsamples + src;
        output[offset_out] = valid ? input[offset_in] : 0.0f;
    }
}

__global__ void build_warp_index_map_kernel(
    std::int32_t* indices,
    int64_t nsamples,
    double accel_fact)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= nsamples) return;
    double x = static_cast<double>(idx);
    int64_t src = llround(x + accel_fact * x * (x - static_cast<double>(nsamples)));
    indices[idx] = src >= 0LL && src < nsamples ? static_cast<std::int32_t>(src) : -1;
}

void check_cuda(cudaError_t status, const char* msg) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace

void warp_batch_quadratic_cuda(
    const float* input,
    float* output,
    std::size_t nsamples,
    double accel,
    double tsamp,
    std::size_t nseries,
    cudaStream_t stream)
{
    if (nseries == 0 || nsamples == 0) {
        return;
    }
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("warp_batch_quadratic_cuda: input and output pointers must not be null");
    }

    // Zero acceleration optimization: direct memory copy
    if (std::abs(accel) < 1e-12) {
        if (input != output) {
            check_cuda(cudaMemcpyAsync(
                output, input,
                nseries * nsamples * sizeof(float),
                cudaMemcpyDeviceToDevice, stream),
                "warp zero-accel cudaMemcpyAsync");
        }
        return;
    }

    const double accel_fact = (accel * tsamp) / (2.0 * kSpeedOfLight);
    constexpr int kThreadsPerBlock = 256;
    const int num_blocks = static_cast<int>((nsamples + kThreadsPerBlock - 1) / kThreadsPerBlock);

    warp_batch_quadratic_kernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
        input, output,
        static_cast<int64_t>(nsamples),
        accel_fact,
        static_cast<int>(nseries));

    check_cuda(cudaGetLastError(), "warp_batch_quadratic_kernel launch");
}

void build_warp_index_map_cuda(
    std::int32_t* indices,
    std::size_t nsamples,
    double accel,
    double tsamp,
    cudaStream_t stream)
{
    if (indices == nullptr || nsamples == 0 ||
        nsamples > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Warp index map requires non-null storage and 0 < N <= INT32_MAX");
    }
    if (!std::isfinite(accel) || !std::isfinite(tsamp) || tsamp <= 0.0) {
        throw std::invalid_argument("Warp index map requires finite acceleration and positive finite tsamp");
    }
    // Preserve the legacy zero-acceleration memcpy cutoff exactly.
    const double accel_fact = std::abs(accel) < 1e-12 ? 0.0 :
        (accel * tsamp) / (2.0 * kSpeedOfLight);
    constexpr int kThreadsPerBlock = 256;
    const auto blocks = static_cast<unsigned int>((nsamples + kThreadsPerBlock - 1) / kThreadsPerBlock);
    build_warp_index_map_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        indices, static_cast<int64_t>(nsamples), accel_fact);
    check_cuda(cudaGetLastError(), "build_warp_index_map_cuda kernel launch");
}

void warp_single_quadratic_cuda(
    const float* input,
    float* output,
    std::size_t nsamples,
    double accel,
    double tsamp,
    cudaStream_t stream)
{
    warp_batch_quadratic_cuda(input, output, nsamples, accel, tsamp, 1, stream);
}

}  // namespace gaffa
