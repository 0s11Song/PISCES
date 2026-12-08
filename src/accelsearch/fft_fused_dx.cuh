/* PISCES cuFFTDx dispatch and descriptor lifetime.
 * Copyright (c) 2026 PISCES contributors. */
#pragma once
#include "fft_fused_dx_api.cuh"
#include "accel_dx_bounds.h"

struct AccelDxBackend {
    bool (*group)(int, int, int, int, int, const AccelFftSliceTable *, cudaStream_t);
    bool (*fundamental)(int, int, AccelFundamentalRows, cudaStream_t);
};

/* Native code is linked per SM. An unsupported device, missing dependency,
 * or explicit opt-out uses cuFFT without depending on PTX compatibility. */
static const AccelDxBackend *dx_backend()
{
    static const char *flag = getenv("ACCEL_FUSED_IFFT_DX");
    if (flag && strcmp(flag, "1"))
        return nullptr;
    static const AccelDxBackend backend = []() -> AccelDxBackend {
        switch (callback_device_sm()) {
#ifdef ACCEL_DX_SM70
            case 70: return {accel_dx_group_sm70, accel_dx_fundamental_sm70};
#endif
#ifdef ACCEL_DX_SM75
            case 75: return {accel_dx_group_sm75, accel_dx_fundamental_sm75};
#endif
#ifdef ACCEL_DX_SM86
            case 86: return {accel_dx_group_sm86, accel_dx_fundamental_sm86};
#endif
#ifdef ACCEL_DX_SM89
            case 89: return {accel_dx_group_sm89, accel_dx_fundamental_sm89};
#endif
            default: return {};
        }
    }();
    return backend.group ? &backend : nullptr;
}

static bool dx_length_enabled(int fftlen)
{
    static const char *small = getenv("ACCEL_DX_SMALL");
    return fftlen == 4096 ||
        ((!small || !strcmp(small, "1")) && (fftlen == 2048 || fftlen == 1024));
}

static int dx_power_stride(const AccelFftAccumulateTask *tasks, int count, int batch,
                           int fftlen, long long total_ffts, long long base)
{
    if (!dx_length_enabled(fftlen))
        return 0;
    const int planes = accel_dx_plane_count(total_ffts, batch);
    if (!dx_backend() || !tasks || count <= 0 || !planes || base < 0)
        return 0;
    int width = 0;
    long long seen = 0;
    for (int i = 0; i < count; i++) {
        const auto &t = tasks[i];
        if (t.fftlen != fftlen)
            continue;
        const long long task_planes = (long long)t.ws_len * t.zs_len;
        const long long first = (long long)t.binoffset * ACCEL_NUMBETWEEN;
        if (t.batch_size != batch || t.ws_len <= 0 || t.zs_len <= 0 ||
            !t.pdata || !t.fkern || first < 0 || t.numrs <= 0 ||
            first + t.numrs > fftlen || task_planes > planes - seen ||
            t.fft_base < base || t.fft_base - base != seen * batch * fftlen)
            return 0;
        seen += task_planes;
        width = std::max(width, t.numrs);
    }
    /* The compact destination fits inside the group's old complex tmp region. */
    return seen == planes && width ? ((width + 31) & ~31) + 16 : 0;
}

/* The current single-DM FFT pass serializes group metadata on its main
 * stream. clear_cache() frees the table after the stream(s) are drained.
 * A future concurrent FFT executor needs a table per stream. */
static bool try_dx_group(AccelFftAccumulateTask *tasks, int count, int batch, int len,
                         long long total_ffts, long long base, float *out, int stride,
                         cudaStream_t stream)
{
    const auto *backend = dx_backend();
    const int planes = accel_dx_plane_count(total_ffts, batch);
    if (!backend || !planes || !out || stride <= 0 || stride > 2 * len)
        return false;
    const size_t bytes = sizeof(AccelFftSliceTable) + planes * sizeof(AccelFftProductRow);
    if (bytes > g_dx_rows_size) {
        if (g_dx_rows)
            CUDA_CHECK(cudaFree(g_dx_rows));
        g_dx_rows = nullptr;
        g_dx_rows_size = 0;
        const cudaError_t err = cudaMalloc(&g_dx_rows, bytes);
        if (err == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
        CUDA_CHECK(err);
        g_dx_rows_size = bytes;
    }
    auto *table = static_cast<AccelFftSliceTable *>(g_dx_rows);
    make_fft_slice_rows<<<count, 128, 0, stream>>>(tasks, base, table, batch, out, stride, len);
    CUDA_CHECK(cudaGetLastError());
    static const char *k = getenv("ACCEL_DX_BATCH_REUSE");
    static const int reuse = k && atoi(k) == 1 ? 1 : k && atoi(k) == 2 ? 2 : 4;
    static const char *fpb_flag = getenv("ACCEL_DX_SMALL_FPB");
    const int fpb = len != 4096 && fpb_flag && !strcmp(fpb_flag, "2") ? 2 : 1;
    accel_nvtx_push("fused_dx_group");
    const bool launched = backend->group(len, batch, planes, reuse, fpb, table, stream);
    accel_nvtx_pop();
    if (!launched)
        return false;
    CUDA_CHECK(cudaGetLastError());
    static unsigned reported = 0;
    const unsigned bit = 1u << power_group_index(len);
    if (!(reported & bit)) {
        fprintf(stderr, "[accel_dx] active fftlen=%d batch_reuse=%d stride=%d fpb=%d\n",
                len, reuse, stride, fpb);
        reported |= bit;
    }
    return true;
}

/* Regular batch-major powers need neither a per-template descriptor table
 * nor a change to the jerk tile scheduler. Reuse the preallocated output.
 * A wrapped interval or unsupported FFT length must use the original cuFFT. */
static bool try_dx_regular(int fftlen, int first, int width, int batch, int numws, int numzs,
                           const fcomplex *pdata, const fcomplex *kernels, float *powers,
                           long long stride, cudaStream_t stream)
{
    const auto *backend = dx_backend();
    const long long planes = (long long)numws * numzs;
    if (!backend || !dx_length_enabled(fftlen) || !pdata || !kernels || !powers ||
        numws <= 0 || numzs <= 0 || batch <= 0 || planes > 65535 ||
        !accel_fft_output_window_valid(fftlen, first, width) || stride < planes * width)
        return false;
    const AccelFundamentalRows row = {pdata, kernels, powers, stride,
                                     (unsigned)batch, first, width};
    const bool launched = backend->fundamental(fftlen, (int)planes, row, stream);
    if (launched)
        CUDA_CHECK(cudaGetLastError());
    return launched;
}

static int try_dx_fundamental(int fftlen, int binoffset, const ffdotpows_cu *fundamental,
                              fcomplex *pdata, fcomplex *kernels, int batch,
                              long long stride, cudaStream_t stream)
{
    static const char *flag = getenv("ACCEL_DX_STAGE0");
    const long long first = (long long)binoffset * ACCEL_NUMBETWEEN;
    if ((flag && strcmp(flag, "1")) || !fundamental || !fundamental->powers ||
        batch <= 0 || first < 0 || first > fftlen)
        return 0;
    for (int b = 1; b < batch; b++)
        if (fundamental[b].numws != fundamental->numws || fundamental[b].numzs != fundamental->numzs ||
            fundamental[b].numrs != fundamental->numrs ||
            fundamental[b].powers != fundamental->powers + b * stride)
            return 0;
    accel_nvtx_push("fused_dx_stage0");
    const bool launched = try_dx_regular(fftlen, (int)first, fundamental->numrs, batch,
        fundamental->numws, fundamental->numzs, pdata, kernels, fundamental->powers, stride, stream);
    accel_nvtx_pop();
    if (!launched)
        return 0;
    static unsigned reported = 0;
    const unsigned bit = 1u << power_group_index(fftlen);
    if (!(reported & bit)) {
        fprintf(stderr, "[accel_dx] stage0 active fftlen=%d batch_reuse=4 numzs=%d numws=%d\n",
                fftlen, fundamental->numzs, fundamental->numws);
        reported |= bit;
    }
    return 1;
}
