#pragma once

#include "common.h"
#include "header.h"

class NativeRfiCacheWriter;
class NativeRfiCacheReader;

struct GulpSpan {
    size_t sample_start = 0;
    size_t valid_samples = 0;
    size_t padded_samples = 0;
    bool is_last = false;
};

/* Native unsigned 8-bit PSRFITS samples are [time][pol][channel]. Each
   intersected SUBINT has four channel vectors: A, B, C and DAT_WTS. */
struct FitsU8Layout {
    int nchans, npol, planes, nsblk, first_sample;
};

class RawReader {
public:
    RawReader(const ObsHeader& header, size_t gulp_size, size_t delay_samples,
              NativeRfiCacheWriter* writer = nullptr, const NativeRfiCacheReader* cache = nullptr);
    ~RawReader();

    bool open();
    void close();
    void set_cache_writer(NativeRfiCacheWriter* writer);

    size_t get_total_gulps() const { return spans_.size(); }
    const GulpSpan& get_span(size_t gulp_idx) const { return spans_[gulp_idx]; }
    size_t get_max_padded_samples() const { return max_padded_samples_; }
    size_t get_raw_bytes_per_sample() const { return bytes_per_sample_; }

    void set_overlap_reuse(bool enable) { enable_overlap_reuse_ = enable; }
    void reset_overlap() {
        last_gulp_idx_ = last_stokes_gulp_ = (size_t)-1;
        overlap_buffer_.clear(); stokes_overlap_.clear(); valid_overlap_.clear();
    }

    // Read gulp data into host buffer (pinned memory)
    bool read_gulp(size_t gulp_idx, void* h_buffer, float* h_weights = nullptr);
    // Calibrated, DAT_WTS-weighted Stokes I [time][channel].
    // Optional validity has the same shape; zero weight/padded samples are invalid.
    bool read_stokes_gulp(size_t gulp_idx, float* h_stokes_i, uint8_t* valid = nullptr);
    bool supports_fits_u8() const;
    FitsU8Layout fits_u8_layout(size_t gulp_idx) const;
    bool read_fits_u8_gulp(size_t gulp_idx, uint8_t* raw, std::vector<float>& coefficients);

private:
    ObsHeader header_;
    NativeRfiCacheWriter* cache_writer_ = nullptr;
    const NativeRfiCacheReader* native_cache_ = nullptr;
    size_t gulp_size_;
    size_t delay_samples_;
    size_t max_padded_samples_ = 0;
    size_t bytes_per_sample_ = 0;
    std::vector<GulpSpan> spans_;

    int fil_fd_ = -1;
    fitsfile* fits_ptr_ = nullptr;
    int col_data_ = 0;
    int col_wts_ = 0;
    int col_scl_ = 0;
    int col_offs_ = 0;
    int col_freq_ = 0;
    int fits_read_type_ = 0;
    size_t fits_row_elements_ = 0;
    bool input_valid_ = false;
    long frequency_row_ = -1;

    std::vector<uint8_t> raw_workspace_;
    std::vector<float> stokes_overlap_;
    std::vector<uint8_t> valid_overlap_;
    size_t last_stokes_gulp_ = (size_t)-1;
    bool read_raw_span(size_t start, size_t count, uint8_t* dst);
    bool read_stokes_span(size_t start, size_t count, float* dst, uint8_t* valid);
    bool read_subint_calibration(size_t absolute, std::vector<float>& weights,
                                 std::vector<float>& scales, std::vector<float>& offsets);

    // Buffer for PSRFITS row reading when unaligned
    std::vector<uint8_t> fits_row_buffer_;

    // Overlap reuse in memory
    std::vector<uint8_t> overlap_buffer_;
    size_t last_gulp_idx_ = (size_t)-1;
    bool enable_overlap_reuse_ = true;
};
