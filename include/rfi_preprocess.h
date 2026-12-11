#pragma once
#include "raw_io.h"
#include "iqrm_gpu.cuh"
#include <deque>
#include <functional>
#include <future>

class NativeRfiCacheWriter;
class NativeRfiCacheReader;

// GULP channel detector and sequential replacement state. IQRM sigma/radius
// remain caller settings; coarse/refine and persistence follow the GULP main.
class RfiPreprocessor {
public:
    RfiPreprocessor(int nchan, size_t max_samples, const IqrmConfig& config,
                    const std::vector<int>& zap, bool iqrm, bool zerodm,
                    bool record_mean = false);
    ~RfiPreprocessor();
    RfiPreprocessor(const RfiPreprocessor&) = delete;
    RfiPreprocessor& operator=(const RfiPreprocessor&) = delete;
    void process(float* values, size_t samples, float* transposed = nullptr, size_t pitch = 0);
    void process_native(const uint8_t* values, size_t samples, int nbits,
                        bool signed_samples, float* output, float* transposed = nullptr,
                        size_t pitch = 0);
    void process_fits_u8(const uint8_t* values, size_t samples, const FitsU8Layout& layout,
                         const std::vector<float>& coefficients, float* output,
                         float* transposed = nullptr, size_t pitch = 0);
    const std::vector<uint8_t>& detector_mask() const;
    const std::vector<uint8_t>& applied_mask() const;
    float replacement() const;
    float baseline() const;
    const float* recorded_means() const;
    std::vector<double> detector_fractions() const;
private:
    void process_loaded(float* output, size_t samples, float* transposed, size_t pitch);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Each logical gulp is cleaned once, in chronological order. Delay lookahead
// reuses cleaned following gulps rather than reapplying the current mask.
class RfiGulpReader {
public:
    using RawSink = std::function<void(const float*, const uint8_t*, size_t)>;
    RfiGulpReader(const ObsHeader& header, size_t gulp, const IqrmConfig& config,
                  const std::vector<int>& zap, bool iqrm, bool zerodm,
                  RawSink sink = {}, size_t sink_gulps = 0,
                  NativeRfiCacheWriter* writer = nullptr);
    ~RfiGulpReader();
    bool read(size_t gulp_index, size_t padded_samples, float* output, uint8_t* valid);
    bool prepare_resident(size_t end, float* transposed, size_t pitch, size_t ring_samples = 0);
    std::vector<double> detector_fractions() const;
private:
    bool read_next(float* transposed = nullptr, size_t pitch = 0, size_t ring_samples = 0);
    bool read_input(size_t index);
    struct Block { size_t start; std::vector<float> values; };
    int nchan_;
    size_t gulp_, nsamples_, next_ = 0, sink_gulps_;
    RawReader reader_;
    RfiPreprocessor processor_;
    RawSink sink_;
    NativeRfiCacheWriter* writer_;
    std::deque<Block> blocks_;
    std::vector<float> raw_;
    std::vector<uint8_t> valid_;
    int nbits_;
    bool signed_samples_, native_input_, fits_u8_input_, calibrated_prefetch_, timing_;
    uint8_t* input_host_[2] = {};
    std::vector<float> fits_coeff_[2];
    std::future<bool> input_prefetch_;
    double read_seconds_=0, read_wait_seconds_=0, process_seconds_=0;
};

/* Read a native RAM cache into the frequency-major GPU fold buffer. Only
   the working span is expanded; original integer FILTERBANK samples cross
   PCIe in their packed representation. The cache stays read-only. */
class CachedRfiGulpReader {
public:
    CachedRfiGulpReader(const ObsHeader& header, size_t gulp, size_t max_padded_samples,
                        const NativeRfiCacheReader& cache, bool preprocess, bool zerodm);
    ~CachedRfiGulpReader();
    CachedRfiGulpReader(const CachedRfiGulpReader&) = delete;
    CachedRfiGulpReader& operator=(const CachedRfiGulpReader&) = delete;
    // Enqueue on the fold stream, output pitch=padded_samples.
    bool prepare(size_t gulp_index, size_t padded_samples, float* transposed, cudaStream_t stream);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Same comma/whitespace/closed-range syntax accepted by GULP.
std::vector<int> load_rfi_zap(const std::string& filename, int nchan);
