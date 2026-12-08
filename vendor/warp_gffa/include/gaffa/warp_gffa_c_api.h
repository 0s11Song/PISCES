#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t series_index;
    double accel;
    double period;
    double frequency;
    uint32_t width;
    double duty_cycle;
    uint32_t width_index;
    uint32_t period_index;
    uint32_t phase;
    uint32_t shift;
    uint32_t bins;
    float snr;
} CWarpPeak;

typedef struct {
    int device_id;
    size_t nsamples;
    double tsamp;
    double period_min;
    double period_max;
    size_t bins_min;
    size_t bins_max;
    size_t min_periods;
    double duty_cycle_max;
    double width_trial_spacing;
    size_t series_tile_size;
    int enable_gpu_preprocess;
    double running_median_width_seconds;
} CWarpSearcherConfig;

typedef void* WarpSearcherHandle;

WarpSearcherHandle warp_gffa_searcher_create(const CWarpSearcherConfig* config,
                                             char* error_buf,
                                             size_t error_buf_len);

void warp_gffa_searcher_destroy(WarpSearcherHandle handle);

int warp_gffa_load_batch(WarpSearcherHandle handle,
                         const float* host_batch,
                         size_t nseries,
                         int preprocess_on_gpu,
                         char* error_buf,
                         size_t error_buf_len);

// Additive API: input is device memory on the searcher's configured device.
// Producer work must be complete; the input may be released on return.
int warp_gffa_load_batch_device(WarpSearcherHandle handle,
                                const float* device_batch,
                                size_t nseries,
                                int preprocess_on_gpu,
                                char* error_buf,
                                size_t error_buf_len);

// Additive stream-aware API. Waits only for producer_stream and completes its
// owned copy/preprocessing before returning; caller input can then be released.
int warp_gffa_load_batch_device_on_stream(WarpSearcherHandle handle,
                                const float* device_batch, size_t nseries,
                                int preprocess_on_gpu, void* producer_stream,
                                char* error_buf, size_t error_buf_len);

int warp_gffa_search_accel(WarpSearcherHandle handle,
                           double accel,
                           float snr_threshold,
                           CWarpPeak** out_peaks,
                           size_t* out_count,
                           char* error_buf,
                           size_t error_buf_len);

void warp_gffa_free_peaks(CWarpPeak* peaks);

void warp_gffa_cuda_warp_batch(const float* d_in,
                               float* d_out,
                               size_t nsamples,
                               double accel,
                               double tsamp,
                               size_t nseries,
                               void* stream);


#ifdef __cplusplus
}
#endif
