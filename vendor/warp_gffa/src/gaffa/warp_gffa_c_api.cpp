#include "gaffa/warp_gffa_c_api.h"
#include "gaffa/warp_ffa_searcher.h"

#include <cstring>
#include <exception>
#include <vector>

static void set_error(char* error_buf, size_t error_buf_len, const char* msg) {
    if (error_buf && error_buf_len > 0) {
        std::strncpy(error_buf, msg, error_buf_len - 1);
        error_buf[error_buf_len - 1] = 0;
    }
}

extern "C" {

WarpSearcherHandle warp_gffa_searcher_create(const CWarpSearcherConfig* config,
                                             char* error_buf,
                                             size_t error_buf_len) {
    if (!config) {
        set_error(error_buf, error_buf_len, "Config pointer is null");
        return nullptr;
    }
    try {
        gaffa::WarpFfaSearcherOptions opts{
            .device_id = config->device_id,
            .nsamples = config->nsamples,
            .tsamp = config->tsamp,
            .period_min = config->period_min,
            .period_max = config->period_max,
            .bins_min = config->bins_min,
            .bins_max = config->bins_max,
            .min_periods = config->min_periods,
            .duty_cycle_max = config->duty_cycle_max,
            .width_trial_spacing = config->width_trial_spacing,
            .series_tile_size = config->series_tile_size,
            .enable_gpu_preprocess = (config->enable_gpu_preprocess != 0),
            .running_median_width_seconds = config->running_median_width_seconds,
        };
        auto* searcher = new gaffa::WarpFfaSearcher(opts);
        return static_cast<WarpSearcherHandle>(searcher);
    } catch (const std::exception& e) {
        set_error(error_buf, error_buf_len, e.what());
        return nullptr;
    } catch (...) {
        set_error(error_buf, error_buf_len, "Unknown exception in warp_gffa_searcher_create");
        return nullptr;
    }
}

void warp_gffa_searcher_destroy(WarpSearcherHandle handle) {
    if (handle) {
        auto* searcher = static_cast<gaffa::WarpFfaSearcher*>(handle);
        delete searcher;
    }
}

int warp_gffa_load_batch(WarpSearcherHandle handle,
                         const float* host_batch,
                         size_t nseries,
                         int preprocess_on_gpu,
                         char* error_buf,
                         size_t error_buf_len) {
    if (!handle) {
        set_error(error_buf, error_buf_len, "Handle is null");
        return -1;
    }
    try {
        auto* searcher = static_cast<gaffa::WarpFfaSearcher*>(handle);
        searcher->load_dm_batch(host_batch, nseries, preprocess_on_gpu != 0);
        return 0;
    } catch (const std::exception& e) {
        set_error(error_buf, error_buf_len, e.what());
        return -1;
    } catch (...) {
        set_error(error_buf, error_buf_len, "Unknown exception in warp_gffa_load_batch");
        return -1;
    }
}

int warp_gffa_load_batch_device(WarpSearcherHandle handle,
                                const float* device_batch,
                                size_t nseries,
                                int preprocess_on_gpu,
                                char* error_buf,
                                size_t error_buf_len) {
    if (!handle) {
        set_error(error_buf, error_buf_len, "Handle is null");
        return -1;
    }
    try {
        auto* searcher = static_cast<gaffa::WarpFfaSearcher*>(handle);
        searcher->load_dm_batch_device(device_batch, nseries, preprocess_on_gpu != 0);
        return 0;
    } catch (const std::exception& e) {
        set_error(error_buf, error_buf_len, e.what());
        return -1;
    } catch (...) {
        set_error(error_buf, error_buf_len, "Unknown exception in warp_gffa_load_batch_device");
        return -1;
    }
}

int warp_gffa_load_batch_device_on_stream(WarpSearcherHandle handle,
                                const float* device_batch,
                                size_t nseries,
                                int preprocess_on_gpu,
                                void* producer_stream,
                                char* error_buf,
                                size_t error_buf_len) {
    if (!handle) {
        set_error(error_buf, error_buf_len, "Handle is null");
        return -1;
    }
    try {
        auto* searcher = static_cast<gaffa::WarpFfaSearcher*>(handle);
        searcher->load_dm_batch_device(device_batch, nseries, preprocess_on_gpu != 0,
                                       static_cast<cudaStream_t>(producer_stream));
        return 0;
    } catch (const std::exception& e) {
        set_error(error_buf, error_buf_len, e.what());
        return -1;
    } catch (...) {
        set_error(error_buf, error_buf_len, "Unknown exception in warp_gffa_load_batch_device_on_stream");
        return -1;
    }
}

int warp_gffa_search_accel(WarpSearcherHandle handle,
                           double accel,
                           float snr_threshold,
                           CWarpPeak** out_peaks,
                           size_t* out_count,
                           char* error_buf,
                           size_t error_buf_len) {
    if (!handle || !out_peaks || !out_count) {
        set_error(error_buf, error_buf_len, "Invalid arguments to warp_gffa_search_accel");
        return -1;
    }
    try {
        auto* searcher = static_cast<gaffa::WarpFfaSearcher*>(handle);
        std::vector<gaffa::WarpFfaPeak> peaks = searcher->search_acceleration(accel, snr_threshold);

        *out_count = peaks.size();
        if (peaks.empty()) {
            *out_peaks = nullptr;
            return 0;
        }

        auto* c_peaks = new CWarpPeak[peaks.size()];
        for (size_t i = 0; i < peaks.size(); ++i) {
            c_peaks[i] = CWarpPeak{
                .series_index = static_cast<uint32_t>(peaks[i].series_index),
                .accel = peaks[i].accel,
                .period = peaks[i].period,
                .frequency = peaks[i].frequency,
                .width = static_cast<uint32_t>(peaks[i].width),
                .duty_cycle = peaks[i].duty_cycle,
                .width_index = static_cast<uint32_t>(peaks[i].width_index),
                .period_index = static_cast<uint32_t>(peaks[i].period_index),
                .phase = static_cast<uint32_t>(peaks[i].phase),
                .shift = static_cast<uint32_t>(peaks[i].shift),
                .bins = static_cast<uint32_t>(peaks[i].bins),
                .snr = peaks[i].snr,
            };
        }
        *out_peaks = c_peaks;
        return 0;
    } catch (const std::exception& e) {
        set_error(error_buf, error_buf_len, e.what());
        return -1;
    } catch (...) {
        set_error(error_buf, error_buf_len, "Unknown exception in warp_gffa_search_accel");
        return -1;
    }
}

void warp_gffa_free_peaks(CWarpPeak* peaks) {
    delete[] peaks;
}

void warp_gffa_cuda_warp_batch(const float* d_in,
                               float* d_out,
                               size_t nsamples,
                               double accel,
                               double tsamp,
                               size_t nseries,
                               void* stream) {
    gaffa::warp_batch_quadratic_cuda(
        d_in, d_out, nsamples, accel, tsamp, nseries, static_cast<cudaStream_t>(stream));
}


}
