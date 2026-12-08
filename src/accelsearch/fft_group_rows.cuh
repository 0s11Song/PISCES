/* PISCES grouped IFFT descriptors shared by cuFFT and cuFFTDx.
 * Copyright (c) 2026 PISCES contributors. */
#pragma once
#include "fft_product_row.cuh"

static __global__ void make_fft_slice_rows(const AccelFftAccumulateTask *tasks, long long group_base,
                                           AccelFftSliceTable *table, unsigned batch, float *powers, int stride, int fftlen = 4096)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        table->batch = batch;
        table->power_stride = stride;
    }
    const auto task = tasks[blockIdx.x];
    if (task.fftlen != fftlen)
        return;
    const long long planes = (long long)task.ws_len * task.zs_len;
    const long long first = (task.fft_base - group_base) / ((long long)fftlen * batch);
    auto *rows = reinterpret_cast<AccelFftProductRow *>(table + 1);
    for (long long plane = threadIdx.x; plane < planes; plane += blockDim.x)
        rows[first + plane] = {task.pdata, task.fkern + plane * fftlen,
                               task.binoffset * ACCEL_NUMBETWEEN, task.numrs,
                               powers ? powers + (first + plane) * batch * stride : nullptr};
}

/* The list driver owns one CUDA device and one FFT stream per process. */
static int callback_device_sm()
{
    static const int sm = []() {
        int device, major, minor;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        return 10 * major + minor;
    }();
    return sm;
}

