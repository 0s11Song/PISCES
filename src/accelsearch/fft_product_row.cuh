/*
 * PISCES acceleration search: Fourier-domain complex product and callback row layout.
 * Copyright (c) 2026 PISCES contributors (PISCES modifications).
 */

#pragma once

#include <cufft.h>
#include "rawtype.h"

struct AccelFftProductRow {
    const fcomplex *data;
    const fcomplex *kernel;
    int first, width; /* Valid inverse-FFT interval, in interpolated bins. */
    float *powers; /* Disjoint compact destination, not cuFFT input/output. */
};

// In template-major order a single descriptor serves every frequency block
// for a (w,z) template. The aligned header precedes a packed array of rows.
struct alignas(AccelFftProductRow) AccelFftSliceTable {
    unsigned batch;
    int power_stride;
};

static __device__ inline cufftComplex fft_conjugate_product(fcomplex x, fcomplex h)
{
    /* Match the explicit grouped pre-kernel's FMUL + FFMA order. */
    return make_float2(__fmaf_rn(x.r,h.r,__fmul_rn(x.i,h.i)),
                       __fmaf_rn(x.i,h.r,-__fmul_rn(x.r,h.i)));
}

/* Power-of-two lengths share the same batch-major row table; only the
 * FFT index shift and mask change. Keep the original complex product. */
template <int FFTLEN = 4096>
static __device__ inline cufftComplex load_product_row(unsigned long long offset, const void *info)
{
    const auto row = static_cast<const AccelFftProductRow *>(info)[offset / FFTLEN];
    const unsigned k = offset & (FFTLEN - 1);
    return fft_conjugate_product(row.data[k], row.kernel[k]);
}

static __device__ inline cufftComplex load_product_slice(unsigned long long offset, const void *info)
{
    const auto *table = static_cast<const AccelFftSliceTable *>(info);
    // cufftMakePlan1d limits the row count to INT_MAX. Tail batches use their actual stride.
    const unsigned row = offset >> 12;
    const unsigned plane = table->batch == 32 ? row >> 5 :
        table->batch == 64 ? row >> 6 : row / table->batch;
    const unsigned b = row - plane * table->batch;
    const auto src = reinterpret_cast<const AccelFftProductRow *>(table + 1)[plane];
    const unsigned k = offset & 4095;
    return fft_conjugate_product(src.data[(size_t)b * 4096 + k], src.kernel[k]);
}

/* Regular output uses (frequency block,w,z,r) order with optional padding
 * after each block. The static Stage 0 callbacks use the same descriptor
 * with a single w row. DX also uses it for sequential jerk subharmonics. */
struct AccelFundamentalRows {
    const fcomplex *data, *kernels;
    float *powers;
    long long stride;
    unsigned batch;
    int first, width;
};

/* Only write to the disjoint compact destination, never another element
 * of cuFFT's in-place complex buffer. This also supports packed strides. */
template<int N>
static __device__ inline void store_batch_compact(unsigned long long offset,
                                                   cufftComplex v, const void *info)
{
    const auto row = static_cast<const AccelFftProductRow *>(info)[offset / N];
    const int r = int(offset & (N - 1)) - row.first;
    if (r >= 0 && r < row.width)
        row.powers[r] = __fmaf_rn(v.x,v.x,__fmul_rn(v.y,v.y)) * (1.0f / (float(N) * float(N)));
}

static __device__ inline void store_slice_compact(unsigned long long offset,
                                                   cufftComplex v, const void *info)
{
    const auto *table = static_cast<const AccelFftSliceTable *>(info);
    const unsigned transform = offset >> 12;
    const unsigned plane = table->batch == 32 ? transform >> 5 :
        table->batch == 64 ? transform >> 6 : transform / table->batch;
    const unsigned b = transform - plane * table->batch;
    const auto row = reinterpret_cast<const AccelFftProductRow *>(table + 1)[plane];
    const int r = int(offset & 4095) - row.first;
    if (r >= 0 && r < row.width)
        row.powers[(size_t)b * table->power_stride + r] =
            __fmaf_rn(v.x,v.x,__fmul_rn(v.y,v.y)) * (1.0f / (4096.0f * 4096.0f));
}
