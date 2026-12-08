#pragma once

#include "header.h"
#include "iqrm_gpu.cuh"
#include <memory>
#include <limits>

/* Internal tmpfs format, not a FITS or SIGPROC container. DATA retains the
   input code width and bit order; PSRFITS calibration is stored separately.
   Cache sample indices are relative to the selected topocentric window. */
size_t native_rfi_cache_bytes(const ObsHeader& header, size_t gulp,
                              size_t samples, bool preprocess, bool zerodm);

class NativeRfiCacheWriter {
public:
    NativeRfiCacheWriter(const std::string& path, const ObsHeader& header,
                         size_t gulp, size_t cached_samples, bool preprocess,
                         bool zerodm, const std::vector<int>& zap,
                         const IqrmConfig& config, bool iqrm,
                         uint64_t max_bytes = std::numeric_limits<uint64_t>::max(),
                         uint64_t reserve_bytes = 0);
    ~NativeRfiCacheWriter();
    NativeRfiCacheWriter(const NativeRfiCacheWriter&) = delete;
    NativeRfiCacheWriter& operator=(const NativeRfiCacheWriter&) = delete;

    void set_signed_samples(bool value);
    void record_data(size_t start, size_t count, const uint8_t* raw);
    void record_calibration(size_t absolute_row, const std::vector<float>& weights,
                            const std::vector<float>& scales, const std::vector<float>& offsets);
    void record_rfi(size_t gulp_index, const uint8_t* applied_mask, float replacement,
                    float baseline, const float* means, size_t valid_samples);
    void finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NativeRfiCacheReader {
public:
    NativeRfiCacheReader(const std::string& path, const ObsHeader& header,
                         size_t gulp, size_t required_samples, bool preprocess,
                         bool zerodm, const std::vector<int>& zap,
                         const IqrmConfig& config, bool iqrm);
    ~NativeRfiCacheReader();
    NativeRfiCacheReader(const NativeRfiCacheReader&) = delete;
    NativeRfiCacheReader& operator=(const NativeRfiCacheReader&) = delete;

    const uint8_t* native_data(size_t start) const;
    size_t row_bytes() const;
    size_t samples() const;
    int stored_planes() const;
    bool signed_samples() const;
    void copy_calibration(size_t absolute_row, std::vector<float>& weights,
                          std::vector<float>& scales, std::vector<float>& offsets) const;

    const uint8_t* mask(size_t gulp_index) const;
    const float* replacements(size_t gulp_index) const;
    float replacement(size_t gulp_index) const;
    float baseline() const;
    const float* means(size_t start) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
