#pragma once

#include "common.h"

struct IqrmConfig {
    float radius_frac = 0.10f; // Radius as fraction of channels (default 0.10)
    float nsigma = 3.0f;       // Sigma threshold (default 3.0)
    double geofactor = 1.5;    // Geometric lag factor (default 1.5)
    int mode = 0;              // 0: Mean, 1: Std
    int radius_channels = 0;  // Explicit channels; 0 uses radius_frac, otherwise 1..nchan-1
    bool edge_supplement = false; // Additional one-sided band-edge test, not part of classic IQRM
};

// Resolve and validate the exact lag radius; default single-channel input returns 0.
int iqrm_radius_channels(int nchan, const IqrmConfig& cfg = IqrmConfig());

// Runs GPU IQRM on 2D float data of shape (nsamp, nchan).
// Sets d_mask[ch] = 1 for flagged bad channels, 0 for clean channels.
// Returns the total count of flagged channels.
int run_iqrm_gpu(
    const float* d_data,
    size_t nsamp,
    int nchan,
    uint8_t* d_mask,
    const IqrmConfig& cfg = IqrmConfig(),
    cudaStream_t stream = 0
);


// Persistent buffers belong to the construction device and stream. run() only
// enqueues work; the caller synchronizes its stream before consuming host data.
// Destruction waits for that stream, releases buffers, and restores current device.
class IqrmWorkspace {
public:
    IqrmWorkspace(int nchan, const IqrmConfig& cfg = IqrmConfig(), cudaStream_t stream = 0);
    ~IqrmWorkspace() noexcept;
    IqrmWorkspace(const IqrmWorkspace&) = delete;
    IqrmWorkspace& operator=(const IqrmWorkspace&) = delete;
    void run(const float* d_data, size_t nsamp, uint8_t* d_mask, cudaStream_t stream = 0);
    /* Apply IQRM to one statistic per channel. Ignored channels neither cast
       nor receive votes and are not set in the returned detector mask. */
    void run_stat(const float* d_stat, const uint8_t* d_ignore,
                  uint8_t* d_mask, cudaStream_t stream = 0);
    /* Robust upper outliers and median amongst the unmasked channels. */
    void flag_outliers(const float* d_stat, const uint8_t* d_ignore,
                       double sigma, uint8_t* d_mask, cudaStream_t stream = 0);
    void masked_median(const float* d_stat, const uint8_t* d_ignore,
                       float* d_median, cudaStream_t stream = 0);
private:
    struct Impl;
    Impl* impl_ = nullptr;
};
