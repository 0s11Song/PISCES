/*
 * PISCES acceleration search: Grouped cuFFT callback plan and row layout.
 * Copyright (c) 2026 PISCES contributors (PISCES modifications).
 */

#ifdef ACCEL_LEGACY_CUFFT_LOAD
extern "C" cufftResult attach_legacy_product(cufftHandle, void *, bool, int, bool);
#else
#include "accel_fft_load_fatbin.h"
#pragma weak cufftXtSetJITCallback
#endif

static __global__ void make_fft_product_rows(const AccelFftAccumulateTask *tasks,
                                             long long group_base,
                                             AccelFftProductRow *rows, int fftlen, float *powers, int stride)
{
    const auto task = tasks[blockIdx.y];
    if (task.fftlen != fftlen)
        return;
    const long long templates = (long long)task.ws_len * task.zs_len;
    const long long count = templates * task.batch_size;
    const long long row_start = (task.fft_base - group_base) / fftlen;
    for (long long j = blockIdx.x * blockDim.x + threadIdx.x; j < count;
         j += gridDim.x * blockDim.x) {
        const int batch = j / templates;
        const long long template_idx = j - batch * templates;
        rows[row_start + j] = {task.pdata + (long long)batch * fftlen,
                               task.fkern + template_idx * fftlen,
                               task.binoffset * ACCEL_NUMBETWEEN, task.numrs,
                               powers ? powers + (row_start + j) * stride : nullptr};
    }
}

static bool callback_slice_layout(int batch_size)
{
#ifdef ACCEL_LEGACY_CUFFT_LOAD
    static const char *layout = getenv("ACCEL_CB_LAYOUT");
    if (layout)
        return strcmp(layout, "zb") == 0;
    // The GTX 1080 Ti measured faster in batch-major order.
    return callback_device_sm() != 61;
#else
    // On the tested Ampere JIT plan template-major order wins at 32 blocks.
    return batch_size == 32 && callback_device_sm() == 86;
#endif
}

/* A failed small-length plan must not disable the validated 4096 path. */
static unsigned callback_unavailable_mask = 0;

static unsigned callback_length_bit(int fftlen)
{
    return fftlen == 4096 ? 1u : fftlen == 2048 ? 2u : fftlen == 1024 ? 4u : 0u;
}

/* The smaller static plans were validated on sm_86 with CUDA 11.3.
 * The JIT extension changed low bits of the raw powers and ran slower;
 * do not dispatch it on modern cuFFT. Other legacy GPUs may opt in. */
static bool callback_group_enabled(int fftlen, int batch_size)
{
    if (fftlen == 4096)
        return !(callback_unavailable_mask & 1u);
#ifdef ACCEL_LEGACY_CUFFT_LOAD
    static const char *flag = getenv("ACCEL_CUFFT_LOAD_SMALL");
    const unsigned bit = callback_length_bit(fftlen);
    const bool enabled = flag ? strcmp(flag, "1") == 0 :
        callback_device_sm() == 86 && batch_size >= 32;
    return bit && enabled && !(callback_unavailable_mask & bit);
#else
    return false;
#endif
}

static bool want_fft_load_callback(int batch_size)
{
    static const char *flag = getenv("ACCEL_CUFFT_LOAD_CALLBACK");
    if (flag)
        return strcmp(flag, "1") == 0;
#ifdef ACCEL_LEGACY_CUFFT_LOAD
    const int sm = callback_device_sm();
    return (sm == 61 && batch_size == 32) ||
           ((sm == 75 || sm == 86) && (batch_size == 32 || batch_size == 64));
#else
    return false;
#endif
}

/* Allocate compact rows separately from cuFFT's in-place complex
 * buffer. Small and large lengths have independent plan fallback. */
static unsigned store_unavailable_mask = 0;

static int fft_power_stride(const AccelFftAccumulateTask *tasks, int task_count,
                            int batch_size, int fftlen)
{
#ifndef ACCEL_LEGACY_CUFFT_LOAD
    return 0;
#else
    const unsigned bit = callback_length_bit(fftlen);
    if (!bit || (store_unavailable_mask & bit) || !tasks)
        return 0;
    static const char *large = getenv("ACCEL_CUFFT_STORE_4096");
    static const char *small = getenv("ACCEL_CUFFT_STORE_SMALL");
    const bool on = callback_device_sm() == 86 &&
        (batch_size == 32 || batch_size == 64);
    const bool enabled = fftlen == 4096 ?
        (large ? strcmp(large, "1") == 0 : on) : (small && strcmp(small, "1") == 0);
    if (!enabled)
        return 0;
    int width = 0;
    for (int i = 0; i < task_count; i++) {
        const auto &task = tasks[i];
        if (task.fftlen != fftlen)
            continue;
        if (task.binoffset < 0 || task.numrs <= 0 ||
            (long long)task.binoffset * ACCEL_NUMBETWEEN + task.numrs > fftlen)
            return 0;
        width = std::max(width, task.numrs);
    }
    /* Align to a sector, optionally add a 64-byte pad for set conflicts. */
    static const char *pad = getenv("ACCEL_CUFFT_POWER_PAD");
    return width ? ((width + 31) & ~31) + (pad && strcmp(pad,"0") == 0 ? 0 : 16) : 0;
#endif
}

static bool try_fft_load_callback(AccelFftAccumulateTask *tasks, int task_count,
                                  long long total_ffts, int batch_size, long long group_base,
                                  fcomplex *tmp_array, cudaStream_t stream, int fftlen,
                                  float *powers, int power_stride, bool *stored)
{
    *stored = false;
    const bool store_power = powers != nullptr;
    if (total_ffts <= 0 || total_ffts > INT_MAX)
        return false;

    CufftParams params = {};
    params.rank = 1;
    params.n[0] = params.idist = params.odist = fftlen;
    params.istride = params.ostride = 1;
    params.batch = (int)total_ffts;
    /* Small transforms use batch-major order. The existing gather only
     * transposes the 4096 group. */
    const bool slice = fftlen == 4096 && callback_slice_layout(batch_size);
    // Equal FFT counts can have different numbers of slices at the list tail.
    params.load_callback = slice ? batch_size + 1 : 1;
    if (store_power)
        params.load_callback |= 0x10000000;
    const size_t info_size = slice ? sizeof(AccelFftSliceTable) +
        sizeof(AccelFftProductRow) * (total_ffts / batch_size) : sizeof(AccelFftProductRow) * total_ffts;

    cufftHandle plan = 0;
    size_t workspace_size = 0;
    void *rows = NULL;
    if (!find_in_cache(&params, &plan, &workspace_size, &rows)) {
#ifdef ACCEL_LEGACY_CUFFT_LOAD
        cufftResult result = cufftCreate(&plan);
#else
        cufftResult result = cufftXtSetJITCallback ? cufftCreate(&plan) : CUFFT_NOT_SUPPORTED;
#endif
        if (result == CUFFT_SUCCESS)
            result = cufftSetAutoAllocation(plan, 0);
        if (result == CUFFT_SUCCESS &&
            cudaMalloc(&rows, info_size) != cudaSuccess) {
            cudaGetLastError();
            result = CUFFT_ALLOC_FAILED;
        }
#ifndef ACCEL_LEGACY_CUFFT_LOAD
        if (result == CUFFT_SUCCESS)
            result = cufftXtSetJITCallback(plan, slice ? "accel_load_slices_4096" : "accel_load_product_4096",
                accel_fft_load_fatbin, sizeof(accel_fft_load_fatbin), CUFFT_CB_LD_COMPLEX, &rows);
#endif
        if (result == CUFFT_SUCCESS)
            result = cufftMakePlan1d(plan, fftlen, CUFFT_C2C, (int)total_ffts, &workspace_size);
#ifdef ACCEL_LEGACY_CUFFT_LOAD
        // Legacy registration follows plan creation and can change its work area.
        if (result == CUFFT_SUCCESS)
            result = attach_legacy_product(plan, rows, slice, fftlen, store_power);
        if (result == CUFFT_SUCCESS)
            result = cufftGetSize(plan, &workspace_size);
#endif
        if (result != CUFFT_SUCCESS) {
            if (plan) cufftDestroy(plan);
            if (rows) CUDA_CHECK(cudaFree(rows));
            if (store_power) {
                store_unavailable_mask |= callback_length_bit(fftlen);
                fprintf(stderr, "cuFFT %d load/store callback unavailable (%d), using load-only\n", fftlen, (int)result);
                return try_fft_load_callback(tasks, task_count, total_ffts, batch_size,
                    group_base, tmp_array, stream, fftlen, nullptr, 0, stored);
            }
            fprintf(stderr, "cuFFT load callback unavailable (%d), using explicit product kernel\n", (int)result);
            callback_unavailable_mask |= callback_length_bit(fftlen);
            return false;
        }
        add_to_cache(&params, plan, workspace_size, rows);
    }
    if (workspace_size) {
        ensure_cufft_shared_workspace(workspace_size);
        CHECK_CUFFT_ERRORS(cufftSetWorkArea(plan, g_cufft_shared_workspace));
    }
    CHECK_CUFFT_ERRORS(cufftSetStream(plan, stream));
    if (slice)
        make_fft_slice_rows<<<task_count, 128, 0, stream>>>(
            tasks, group_base, static_cast<AccelFftSliceTable *>(rows), batch_size, powers, power_stride);
    else
        make_fft_product_rows<<<dim3(32, task_count), 128, 0, stream>>>(
            tasks, group_base, (AccelFftProductRow *)rows, fftlen, powers, power_stride);
    CUDA_CHECK(cudaGetLastError());
    accel_nvtx_push(store_power ? "cufft_inverse_grouped_load_store_power" :
                                  "cufft_inverse_grouped_load_product");
    CHECK_CUFFT_ERRORS(cufftExecC2C(plan, (cufftComplex *)tmp_array,
                                    (cufftComplex *)tmp_array, CUFFT_INVERSE));
    accel_nvtx_pop();
    static unsigned reported = 0;
    if (!(reported & callback_length_bit(fftlen))) {
#ifdef ACCEL_LEGACY_CUFFT_LOAD
        const char *backend = "static";
#else
        const char *backend = "jit";
#endif
        fprintf(stderr, "[accel_cufft_callback] active fftlen=%d layout=%s backend=%s\n",
                fftlen, slice ? "zb" : "bz", backend);
        reported |= callback_length_bit(fftlen);
    }
    *stored = store_power;
    static unsigned reported_store = 0;
    if (store_power && !(reported_store & callback_length_bit(fftlen))) {
        fprintf(stderr, "[accel_cufft_callback] store_power fftlen=%d layout=%s stride=%d\n", fftlen, slice ? "zb" : "bz", power_stride);
        reported_store |= callback_length_bit(fftlen);
    }
    return true;
}
