/* PISCES fused Fourier-domain convolution using cuFFTDx.
 * Copyright (c) 2026 PISCES contributors.
 *
 * Each block reuses a (w,z) template for K frequency blocks. Complex products
 * and inverse FFTs remain in registers/shared memory; only valid real powers
 * are written. Distinct FFT implementations may differ in FP32 rounding.
 */
#include <cstdio>
#include <cstdlib>
#include <cufftdx.hpp>
#include "fft_fused_dx_api.cuh"
#include "accel_dx_bounds.h"

#ifndef ACCEL_DX_NATIVE_SM
#error Compile this file for one native SM with ACCEL_DX_NATIVE_SM defined.
#endif
#define DX_JOIN_(a,b) a##b
#define DX_JOIN(a,b) DX_JOIN_(a,b)

template<int N, int FPB>
using AccelDxFFT = decltype(cufftdx::Block() + cufftdx::Size<N>() +
    cufftdx::Type<cufftdx::fft_type::c2c>() +
    cufftdx::Direction<cufftdx::fft_direction::inverse>() +
    cufftdx::Precision<float>() + cufftdx::ElementsPerThread<16>() +
    cufftdx::FFTsPerBlock<FPB>() + cufftdx::SM<ACCEL_DX_NATIVE_SM * 10>());

/* Layout: grid x tiles frequency blocks, grid y enumerates templates.
 * FPB lanes share one block but not an FFT; inactive tail lanes still execute
 * all butterflies and barriers so a partial batch cannot deadlock. */
template<int K, int N, int FPB, class FFT = AccelDxFFT<N, FPB>>
__launch_bounds__(FFT::max_threads_per_block)
__global__ void accel_dx_group_kernel(const AccelFftSliceTable *table)
{
    using C = typename FFT::value_type;
    extern __shared__ __align__(16) unsigned char shared[];
    const auto &row = reinterpret_cast<const AccelFftProductRow *>(table + 1)[blockIdx.y];
    const unsigned first_b = blockIdx.x * (K * FPB);
    const unsigned steps = min((unsigned)K, (table->batch - first_b + FPB - 1) / FPB);
    fcomplex h[FFT::storage_size];
    C x[FFT::storage_size];
    #pragma unroll
    for (int i = 0; i < FFT::elements_per_thread; i++)
        h[i] = row.kernel[threadIdx.x + i * FFT::stride];
    for (unsigned j = 0; j < steps; j++) {
        const unsigned b = first_b + j * FPB + threadIdx.y;
        const bool active = FPB == 1 || b < table->batch;
        const fcomplex *d = active ? row.data + (size_t)b * N : nullptr;
        #pragma unroll
        for (int i = 0; i < FFT::elements_per_thread; i++) {
            if (active) {
                const auto v = fft_conjugate_product(d[threadIdx.x + i * FFT::stride], h[i]);
                x[i] = C{v.x, v.y};
            } else {
                x[i] = C{0.0f, 0.0f};
            }
        }
        FFT().execute(x, shared);
        if (active) {
            float *out = row.powers + (size_t)b * table->power_stride;
            #pragma unroll
            for (int i = 0; i < FFT::elements_per_thread; i++) {
                const int r = int(threadIdx.x + i * FFT::stride) - row.first;
                if (r >= 0 && r < row.width)
                    out[r] = __fmaf_rn(x[i].x, x[i].x, __fmul_rn(x[i].y, x[i].y)) *
                             (1.0f / (float(N) * float(N)));
            }
        }
        /* execute() can use shared memory until the last warp returns. */
        if (j + 1 < steps)
            __syncthreads();
    }
}

/* Write the existing padded power plane in (b,w,z,r) order. The grid y
 * enumerates flattened (w,z) templates, also for a single w row. This is
 * used by Stage 0 and the sequential jerk accumulator. */
template<int K, int N, class FFT = AccelDxFFT<N, 1>>
__launch_bounds__(FFT::max_threads_per_block)
__global__ void accel_dx_fundamental_kernel(AccelFundamentalRows row)
{
    using C = typename FFT::value_type;
    extern __shared__ __align__(16) unsigned char shared[];
    const unsigned plane = blockIdx.y, b0 = blockIdx.x * K;
    const unsigned end = min(b0 + K, row.batch);
    fcomplex h[FFT::storage_size];
    C x[FFT::storage_size];
    #pragma unroll
    for (int i = 0; i < FFT::elements_per_thread; i++)
        h[i] = row.kernels[(size_t)plane * N + threadIdx.x + i * FFT::stride];
    for (unsigned b = b0; b < end; b++) {
        const fcomplex *d = row.data + (size_t)b * N;
        #pragma unroll
        for (int i = 0; i < FFT::elements_per_thread; i++) {
            const auto v = fft_conjugate_product(d[threadIdx.x + i * FFT::stride], h[i]);
            x[i] = C{v.x, v.y};
        }
        FFT().execute(x, shared);
        float *out = row.powers + (size_t)b * row.stride + (size_t)plane * row.width;
        #pragma unroll
        for (int i = 0; i < FFT::elements_per_thread; i++) {
            const int r = int(threadIdx.x + i * FFT::stride) - row.first;
            if (r >= 0 && r < row.width)
                out[r] = __fmaf_rn(x[i].x, x[i].x, __fmul_rn(x[i].y, x[i].y)) *
                         (1.0f / (float(N) * float(N)));
        }
        if (b + 1 < end)
            __syncthreads();
    }
}

/* Check resource availability before submitting an FFT. A rejected native
 * kernel can use cuFFT. Never mask an error from an already submitted FFT.
 * The accelsearch process uses a single selected device. */
template<class FFT, class Kernel>
static bool dx_kernel_available(Kernel kernel)
{
    static_assert(!FFT::requires_workspace, "Fused convolution requires a workspace-free FFT");
    static_assert(FFT::block_dim.z == 1, "Expected one-dimensional FFT threads");
    cudaFuncAttributes attr = {};
    cudaError_t err = cudaFuncGetAttributes(&attr, kernel);
    if (err == cudaSuccess && FFT::shared_memory_size > attr.maxDynamicSharedSizeBytes)
        err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   FFT::shared_memory_size);
    if (err != cudaSuccess) {
        /* Only resource/image incompatibilities are eligible for fallback.
         * An asynchronous failure from earlier work is not recoverable. */
        if (err != cudaErrorInvalidDeviceFunction && err != cudaErrorNoKernelImageForDevice &&
            err != cudaErrorInvalidValue && err != cudaErrorNotSupported) {
            fprintf(stderr, "cuFFTDx kernel resource check failed: %s\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
        cudaGetLastError();
        return false;
    }
    return true;
}

template<int N, int K, int FPB, class FFT = AccelDxFFT<N, FPB>>
static bool launch_group(int batch, int planes, const AccelFftSliceTable *table, cudaStream_t stream)
{
    static_assert(FFT::block_dim.y == FPB, "FFT lanes must map to threadIdx.y");
    static const bool available = dx_kernel_available<FFT>(accel_dx_group_kernel<K, N, FPB>);
    if (!available)
        return false;
    const unsigned tiles = ((unsigned)batch - 1) / (K * FPB) + 1;
    accel_dx_group_kernel<K, N, FPB><<<dim3(tiles, planes), FFT::block_dim,
                                      FFT::shared_memory_size, stream>>>(table);
    return true;
}

template<int N, int FPB>
static bool launch_group_reuse(int batch, int planes, int reuse,
                               const AccelFftSliceTable *table, cudaStream_t stream)
{
    switch (reuse) {
        case 1: return launch_group<N, 1, FPB>(batch, planes, table, stream);
        case 2: return launch_group<N, 2, FPB>(batch, planes, table, stream);
        default: return launch_group<N, 4, FPB>(batch, planes, table, stream);
    }
}

bool DX_JOIN(accel_dx_group_sm, ACCEL_DX_NATIVE_SM)(int fftlen, int batch, int planes,
                 int reuse, int fpb, const AccelFftSliceTable *table, cudaStream_t stream)
{
    if (!table || batch <= 0 || planes <= 0 || planes > 65535)
        return false;
    switch (fftlen) {
        case 4096: return launch_group_reuse<4096, 1>(batch, planes, reuse, table, stream);
        case 2048: return fpb == 2 ? launch_group_reuse<2048, 2>(batch, planes, reuse, table, stream) :
                                    launch_group_reuse<2048, 1>(batch, planes, reuse, table, stream);
        case 1024: return fpb == 2 ? launch_group_reuse<1024, 2>(batch, planes, reuse, table, stream) :
                                    launch_group_reuse<1024, 1>(batch, planes, reuse, table, stream);
        default: return false;
    }
}

template<int N>
static bool launch_regular(int planes, AccelFundamentalRows row, cudaStream_t stream)
{
    using FFT = AccelDxFFT<N, 1>;
    static const bool available = dx_kernel_available<FFT>(accel_dx_fundamental_kernel<4, N>);
    if (!available)
        return false;
    accel_dx_fundamental_kernel<4, N><<<dim3((row.batch - 1) / 4 + 1, planes), FFT::block_dim,
                                        FFT::shared_memory_size, stream>>>(row);
    return true;
}

bool DX_JOIN(accel_dx_fundamental_sm, ACCEL_DX_NATIVE_SM)(int fftlen, int planes,
                                      AccelFundamentalRows row, cudaStream_t stream)
{
    if (planes <= 0 || planes > 65535 || !row.batch)
        return false;
    switch (fftlen) {
        case 4096: return launch_regular<4096>(planes, row, stream);
        case 2048: return launch_regular<2048>(planes, row, stream);
        case 1024: return launch_regular<1024>(planes, row, stream);
        default: return false;
    }
}
