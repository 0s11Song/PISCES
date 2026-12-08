#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gaffa {

// Speed of light in vacuum (m/s)
constexpr double kSpeedOfLight = 299792458.0;

// Peasoup-style quadratic time-domain acceleration coordinate transformation:
//   src(i, a) = round[ i + (a * tsamp / (2 * c)) * i * (i - N) ]
//   y_a[i] = x[src(i, a)]  (or 0.0f if out of bounds)
//
// Warps a batch of device-resident time series:
//   input: device pointer of shape [nseries, nsamples]
//   output: device pointer of shape [nseries, nsamples]
void warp_batch_quadratic_cuda(
    const float* input,
    float* output,
    std::size_t nsamples,
    double accel,
    double tsamp,
    std::size_t nseries,
    cudaStream_t stream = nullptr);

// One shared lookup for all series and FFA prepare groups. Invalid samples are
// represented by -1. nsamples must fit in int32_t; computation uses the same
// double expression and llround rule as warp_batch_quadratic_cuda().
void build_warp_index_map_cuda(
    std::int32_t* indices,
    std::size_t nsamples,
    double accel,
    double tsamp,
    cudaStream_t stream = nullptr);

// Convenience wrapper for single series (nseries = 1)
void warp_single_quadratic_cuda(
    const float* input,
    float* output,
    std::size_t nsamples,
    double accel,
    double tsamp,
    cudaStream_t stream = nullptr);

}  // namespace gaffa
