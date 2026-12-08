/*
 * PISCES acceleration search: CUDA 11.3 static convolution load callbacks.
 * Copyright (c) 2026 PISCES contributors (PISCES modifications).
 */

#include <cufftXt.h>
#include "fft_product_row.cuh"

static __device__ cufftComplex load_batch(void *, size_t offset, void *info, void *)
{
    return load_product_row(offset, info);
}

static __device__ cufftComplex load_slice(void *, size_t offset, void *info, void *)
{
    return load_product_slice(offset, info);
}

/* Each static callback has a compile-time FFT length. */
static __device__ cufftComplex load_batch_2048(void *, size_t offset, void *info, void *)
{
    return load_product_row<2048>(offset, info);
}

static __device__ cufftComplex load_batch_1024(void *, size_t offset, void *info, void *)
{
    return load_product_row<1024>(offset, info);
}

static __device__ cufftCallbackLoadC batch_fn = load_batch;
static __device__ cufftCallbackLoadC batch_fn_2048 = load_batch_2048;
static __device__ cufftCallbackLoadC batch_fn_1024 = load_batch_1024;
static __device__ cufftCallbackLoadC slice_fn = load_slice;

/* Keep each supported FFT length a compile-time constant. */
template<int N>
static __device__ void store_batch_power(void *, size_t offset, cufftComplex v,
                                        void *info, void *)
{
    store_batch_compact<N>(offset, v, info);
}

static __device__ void store_slice_power(void *, size_t offset, cufftComplex v,
                                        void *info, void *)
{
    store_slice_compact(offset, v, info);
}

static __device__ cufftCallbackStoreC batch_store_fn = store_batch_power<4096>;
static __device__ cufftCallbackStoreC batch_store_fn_2048 = store_batch_power<2048>;
static __device__ cufftCallbackStoreC batch_store_fn_1024 = store_batch_power<1024>;
static __device__ cufftCallbackStoreC slice_store_fn = store_slice_power;

extern "C" cufftResult attach_legacy_product(cufftHandle plan, void *info, bool slice, int fftlen, bool store_power)
{
    cufftCallbackLoadC fn;
    cudaError_t err;
    if (fftlen == 2048)
        err = cudaMemcpyFromSymbol(&fn, batch_fn_2048, sizeof(fn));
    else if (fftlen == 1024)
        err = cudaMemcpyFromSymbol(&fn, batch_fn_1024, sizeof(fn));
    else
        err = slice ? cudaMemcpyFromSymbol(&fn, slice_fn, sizeof(fn))
                    : cudaMemcpyFromSymbol(&fn, batch_fn, sizeof(fn));
    if (err != cudaSuccess)
        return CUFFT_INTERNAL_ERROR;
    cufftResult result = cufftXtSetCallback(plan, reinterpret_cast<void **>(&fn), CUFFT_CB_LD_COMPLEX, &info);
    if (result != CUFFT_SUCCESS || !store_power)
        return result;
    cufftCallbackStoreC store_fn;
    if (fftlen == 2048)
        err = cudaMemcpyFromSymbol(&store_fn, batch_store_fn_2048, sizeof(store_fn));
    else if (fftlen == 1024)
        err = cudaMemcpyFromSymbol(&store_fn, batch_store_fn_1024, sizeof(store_fn));
    else
        err = slice ? cudaMemcpyFromSymbol(&store_fn, slice_store_fn, sizeof(store_fn))
                    : cudaMemcpyFromSymbol(&store_fn, batch_store_fn, sizeof(store_fn));
    if (err != cudaSuccess)
        return CUFFT_INTERNAL_ERROR;
    return cufftXtSetCallback(plan, reinterpret_cast<void **>(&store_fn), CUFFT_CB_ST_COMPLEX, &info);
}

// Use template-major transform order for cache reuse and batch-major power order
// for the existing harmonic gather. Each store owns exactly one physical bin.
static __device__ cufftComplex fundamental_load(void *, size_t offset, void *info, void *)
{
    const auto &p = *static_cast<const AccelFundamentalRows *>(info);
    const unsigned transform = offset >> 12, k = offset & 4095;
    const unsigned z = p.batch == 32 ? transform >> 5 :
        p.batch == 64 ? transform >> 6 : transform / p.batch;
    const unsigned b = transform - z * p.batch;
    return fft_conjugate_product(p.data[(size_t)b * 4096 + k], p.kernels[(size_t)z * 4096 + k]);
}

static __device__ void fundamental_store(void *, size_t offset, cufftComplex v, void *info, void *)
{
    const auto &p = *static_cast<const AccelFundamentalRows *>(info);
    const int r = int(offset & 4095) - p.first;
    if (r < 0 || r >= p.width)
        return;
    const unsigned transform = offset >> 12;
    const unsigned z = p.batch == 32 ? transform >> 5 :
        p.batch == 64 ? transform >> 6 : transform / p.batch;
    const unsigned b = transform - z * p.batch;
    p.powers[b * p.stride + (size_t)z * p.width + r] =
        (v.x * v.x + v.y * v.y) * (1.0f / (4096.0f * 4096.0f));
}

static __device__ cufftCallbackLoadC fund_ld = fundamental_load;
static __device__ cufftCallbackStoreC fund_st = fundamental_store;

extern "C" cufftResult attach_fundamental(cufftHandle plan, void *info)
{
    cufftCallbackLoadC ld;
    cufftCallbackStoreC st;
    if (cudaMemcpyFromSymbol(&ld, fund_ld, sizeof(ld)) != cudaSuccess ||
        cudaMemcpyFromSymbol(&st, fund_st, sizeof(st)) != cudaSuccess)
        return CUFFT_INTERNAL_ERROR;
    cufftResult ret = cufftXtSetCallback(plan, reinterpret_cast<void **>(&ld), CUFFT_CB_LD_COMPLEX, &info);
    if (ret != CUFFT_SUCCESS)
        return ret;
    return cufftXtSetCallback(plan, reinterpret_cast<void **>(&st), CUFFT_CB_ST_COMPLEX, &info);
}
