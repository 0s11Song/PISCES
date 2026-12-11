#include "raw_io.h"
#include "native_rfi_cache.h"
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <limits>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <omp.h>

namespace {
bool read_exact(int fd, uint8_t* dst, size_t bytes, off_t offset) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, dst + done, bytes - done, offset + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            std::cerr << "[RawReader] Input short read/error after " << done << " of " << bytes << " bytes\n";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

int optional_column(fitsfile* fp, const char* name) {
    int status = 0, col = 0;
    fits_get_colnum(fp, CASEINSEN, const_cast<char*>(name), &col, &status);
    if (status == COL_NOT_FOUND) return 0;
    return status == 0 ? col : -1;
}

bool read_calibration_fast(fitsfile* fp, int col, long row, size_t count,
                           float fill, std::vector<float>& values) {
    values.assign(count, fill);
    if (col <= 0) return true;
    int status = 0, anynull = 0;
    fits_read_col(fp, TFLOAT, col, row, 1, count, nullptr, values.data(), &anynull, &status);
    if (status || anynull) return false;
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

float raw_value(const uint8_t* raw, size_t idx, const ObsHeader& h) {
    if (h.nbits < 8) {
        size_t bit = idx * h.nbits;
        // PRESTO SIGPROC samples are LSB-group first in header channel order.
        // PSRFITS DATA retains its MSB-group-first packing convention.
        int shift = h.file_type == FileType::FILTERBANK
            ? static_cast<int>(bit % 8) : 8 - h.nbits - static_cast<int>(bit % 8);
        return static_cast<float>((raw[bit / 8] >> shift) & ((1 << h.nbits) - 1));
    }
    if (h.nbits == 8) return h.signed_samples ? static_cast<float>(static_cast<int8_t>(raw[idx])) : raw[idx];
    if (h.nbits == 16) {
        if (h.signed_samples) { int16_t v; memcpy(&v, raw + idx * 2, 2); return v; }
        uint16_t v; memcpy(&v, raw + idx * 2, 2); return v;
    }
    float v; memcpy(&v, raw + idx * 4, 4); return v;
}
}

RawReader::RawReader(const ObsHeader& header, size_t gulp_size, size_t delay_samples,
                     NativeRfiCacheWriter* writer, const NativeRfiCacheReader* cache)
    : header_(header), cache_writer_(writer), native_cache_(cache),
      gulp_size_(gulp_size), delay_samples_(delay_samples) {
    /* A cache contains only the original polarization planes used to form
       Stokes I. Keep the same decode/calibration code for both sources. */
    if (native_cache_) {
        if (cache_writer_ || header_.nsamples > native_cache_->samples()) return;
        header_.npol = native_cache_->stored_planes();
        header_.signed_samples = native_cache_->signed_samples();
    }
    if (gulp_size == 0 || header.nchans <= 0 || header_.npol <= 0 || header.nsamples == 0 ||
        delay_samples > std::numeric_limits<size_t>::max() - gulp_size) return;
    if (header.nbits != 1 && header.nbits != 2 && header.nbits != 4 &&
        header.nbits != 8 && header.nbits != 16 && header.nbits != 32) return;
    if (header.stokes_cache && (header.file_type != FileType::FILTERBANK || header.nbits != 32 || header.npol != 1)) return;
    size_t max_size = std::numeric_limits<size_t>::max();
    if (static_cast<size_t>(header.nchans) > max_size / header_.npol / header.nbits) return;
    size_t bits = static_cast<size_t>(header.nchans) * header_.npol * header.nbits;
    if (bits % 8 != 0) {
        std::cerr << "[RawReader] Non-byte-aligned spectra are not supported\n";
        return;
    }
    bytes_per_sample_ = bits / 8;
    max_padded_samples_ = gulp_size + delay_samples;
    if (max_padded_samples_ > std::numeric_limits<size_t>::max() / bytes_per_sample_) return;
    if (max_padded_samples_ > max_size / header.nchans / sizeof(float)) return;
    for (size_t cur = 0; cur < header.nsamples;) {
        size_t valid = std::min(gulp_size, header.nsamples - cur);
        spans_.push_back({cur, valid, valid + delay_samples, cur + valid == header.nsamples});
        cur += valid;
    }
    input_valid_ = true;
}

RawReader::~RawReader() { close(); }

void RawReader::set_cache_writer(NativeRfiCacheWriter* writer) {
    cache_writer_ = writer;
    if (cache_writer_) cache_writer_->set_signed_samples(header_.signed_samples);
}

bool RawReader::open() {
    close();
    frequency_row_ = -1;
    if (!input_valid_) { std::cerr << "[RawReader] Invalid dimensions/gulp/bit depth\n"; return false; }
    if (native_cache_) return true;
    if (header_.file_type == FileType::FILTERBANK) {
        // SIGPROC nifs does not identify correlation vs Stokes planes.
        if (header_.npol != 1) {
            std::cerr << "[RawReader] Filterbank nifs>1 has ambiguous Stokes semantics; convert to intensity first\n";
            return false;
        }
        fil_fd_ = ::open(header_.filename.c_str(), O_RDONLY);
        if (fil_fd_ >= 0 && cache_writer_) cache_writer_->set_signed_samples(header_.signed_samples);
        return fil_fd_ >= 0;
    }
    if (header_.file_type != FileType::PSRFITS) return false;
    int status = 0;
    fits_open_file(&fits_ptr_, header_.filename.c_str(), READONLY, &status);
    if (!status) fits_movnam_hdu(fits_ptr_, BINARY_TBL, const_cast<char*>("SUBINT"), 0, &status);
    if (!status) fits_get_colnum(fits_ptr_, CASEINSEN, const_cast<char*>("DATA"), &col_data_, &status);
    if (status || header_.samppersubint <= 0) { close(); return false; }
    col_wts_ = optional_column(fits_ptr_, "DAT_WTS");
    col_scl_ = optional_column(fits_ptr_, "DAT_SCL");
    col_offs_ = optional_column(fits_ptr_, "DAT_OFFS");
    col_freq_ = optional_column(fits_ptr_, "DAT_FREQ");
    if (col_wts_ < 0 || col_scl_ < 0 || col_offs_ < 0 || col_freq_ < 0) { close(); return false; }

    int type = 0;
    long repeat = 0, width = 0;
    fits_get_coltype(fits_ptr_, col_data_, &type, &repeat, &width, &status);
    if (status) { close(); return false; }
    const size_t row_samples = static_cast<size_t>(header_.samppersubint) * header_.npol * header_.nchans;
    fits_row_elements_ = row_samples;
    if (header_.nbits < 8) {
        fits_row_elements_ = row_samples * header_.nbits / 8;
        fits_read_type_ = TBYTE;
        if (type == TBIT && header_.nbits == 1) {
            // CFITSIO reports the repeat in bits for X, but reads packed bytes with TBYTE.
            if (repeat != static_cast<long>(row_samples)) status = BAD_DIMEN;
            repeat /= 8;
        } else if (type != TBYTE) {
            status = BAD_DATATYPE;
        }
    } else if (header_.nbits == 8) {
        fits_read_type_ = type == TSBYTE ? TSBYTE : TBYTE;
        if (type != TBYTE && type != TSBYTE) status = BAD_DATATYPE;
        header_.signed_samples = type == TSBYTE;
    } else if (header_.nbits == 16) {
        fits_read_type_ = type == TUSHORT ? TUSHORT : TSHORT;
        if (type != TSHORT && type != TUSHORT) status = BAD_DATATYPE;
        header_.signed_samples = type == TSHORT;
    } else {
        fits_read_type_ = TFLOAT;
        if (type != TFLOAT) status = BAD_DATATYPE;
    }
    if (repeat != static_cast<long>(fits_row_elements_)) status = BAD_DIMEN;
    if (header_.pol_type == "INTEN" && header_.npol != 1) status = BAD_DIMEN;
    if (header_.pol_type == "IQUV" && header_.npol != 4) status = BAD_DIMEN;
    if (header_.pol_type == "AABB" && header_.npol != 2) status = BAD_DIMEN;
    if (header_.pol_type == "AABBCRCI" && header_.npol != 4) status = BAD_DIMEN;
    if (header_.pol_type != "INTEN" && header_.pol_type != "AA+BB" &&
        header_.pol_type != "IQUV" && header_.pol_type != "AABB" && header_.pol_type != "AABBCRCI") status = BAD_DATATYPE;
    if (header_.pol_type == "AA+BB" && header_.npol != 1) status = BAD_DIMEN;
    if (status) {
        std::cerr << "[RawReader] Unsupported/inconsistent DATA type, shape or POL_TYPE\n";
        close(); return false;
    }

    // Pre-validate calibration column shapes
    auto validate_col = [&](int col, size_t expected_count) -> bool {
        if (col <= 0) return true;
        int col_type = 0; long col_repeat = 0, col_width = 0; int col_status = 0;
        fits_get_coltype(fits_ptr_, col, &col_type, &col_repeat, &col_width, &col_status);
        if (col_status || col_repeat != static_cast<long>(expected_count)) return false;
        return true;
    };
    if (!validate_col(col_wts_, header_.nchans) ||
        !validate_col(col_scl_, static_cast<size_t>(header_.npol) * header_.nchans) ||
        !validate_col(col_offs_, static_cast<size_t>(header_.npol) * header_.nchans) ||
        !validate_col(col_freq_, header_.nchans)) {
        std::cerr << "[RawReader] Invalid calibration column shape\n";
        close(); return false;
    }

    fits_row_buffer_.resize(static_cast<size_t>(header_.samppersubint) * bytes_per_sample_);
    if (cache_writer_) cache_writer_->set_signed_samples(header_.signed_samples);
    return true;
}

void RawReader::close() {
    reset_overlap();
    stokes_overlap_.clear(); valid_overlap_.clear(); last_stokes_gulp_ = static_cast<size_t>(-1);
    if (fil_fd_ >= 0) { ::close(fil_fd_); fil_fd_ = -1; }
    if (fits_ptr_) { int status = 0; fits_close_file(fits_ptr_, &status); fits_ptr_ = nullptr; }
}

bool RawReader::read_raw_span(size_t start, size_t count, uint8_t* dst) {
    size_t avail = start < header_.nsamples ? std::min(count, header_.nsamples - start) : 0;
    if (avail < count) memset(dst + avail * bytes_per_sample_, 0, (count - avail) * bytes_per_sample_);
    if (!avail) return true;
    if (native_cache_) {
        std::memcpy(dst, native_cache_->native_data(start), avail * bytes_per_sample_);
        return true;
    }
    const size_t local_start = start;
    start += header_.sample_offset;
    if (header_.file_type == FileType::FILTERBANK) {
        if (fil_fd_ < 0 || !read_exact(fil_fd_, dst, avail * bytes_per_sample_,
            static_cast<off_t>(header_.header_bytes + start * bytes_per_sample_))) return false;
        if (cache_writer_) cache_writer_->record_data(local_start, avail, dst);
        return true;
    }
    if (!fits_ptr_) return false;
    size_t done = 0;
    while (done < avail) {
        size_t sample = start + done, in_row = sample % header_.samppersubint;
        size_t take = std::min(avail - done, static_cast<size_t>(header_.samppersubint) - in_row);
        int status = 0, anynull = 0;
        long row = sample / header_.samppersubint + 1;
        if (in_row == 0 && take == static_cast<size_t>(header_.samppersubint)) {
            fits_read_col(fits_ptr_, fits_read_type_, col_data_, row, 1, fits_row_elements_, nullptr,
                          dst + done * bytes_per_sample_, &anynull, &status);
        } else {
            fits_read_col(fits_ptr_, fits_read_type_, col_data_, row, 1, fits_row_elements_, nullptr,
                          fits_row_buffer_.data(), &anynull, &status);
            memcpy(dst + done * bytes_per_sample_, fits_row_buffer_.data() + in_row * bytes_per_sample_, take * bytes_per_sample_);
        }
        if (status || anynull) { std::cerr << "[RawReader] Failed DATA row " << row << " status=" << status << '\n'; return false; }
        done += take;
    }
    if (cache_writer_) cache_writer_->record_data(local_start, avail, dst);
    return true;
}

bool RawReader::read_gulp(size_t gulp_idx, void* h_buffer, float* h_weights) {
    if (!h_buffer || gulp_idx >= spans_.size()) return false;
    const auto& span = spans_[gulp_idx];
    uint8_t* dst = static_cast<uint8_t*>(h_buffer);
    bool reuse = enable_overlap_reuse_ && gulp_idx > 0 && last_gulp_idx_ == gulp_idx - 1 &&
                 delay_samples_ > 0 && overlap_buffer_.size() == delay_samples_ * bytes_per_sample_;
    size_t reused = reuse ? delay_samples_ : 0;
    if (reuse) memcpy(dst, overlap_buffer_.data(), overlap_buffer_.size());
    if (!read_raw_span(span.sample_start + reused, span.padded_samples - reused, dst + reused * bytes_per_sample_)) {
        reset_overlap(); return false;
    }
    if (h_weights) {
        if (header_.file_type == FileType::PSRFITS && span.padded_samples >
            static_cast<size_t>(header_.samppersubint) - (span.sample_start + header_.sample_offset) % header_.samppersubint) {
            std::cerr << "[RawReader] Per-gulp weight vector cannot represent multiple SUBINT rows; use read_stokes_gulp\n";
            reset_overlap(); return false;
        }
        std::vector<float> weights;
        const size_t row = (span.sample_start + header_.sample_offset) / std::max(1, header_.samppersubint);
        if (native_cache_ && header_.file_type == FileType::PSRFITS) {
            std::vector<float> scales, offsets;
            native_cache_->copy_calibration(row, weights, scales, offsets);
        } else if (!read_calibration_fast(fits_ptr_, col_wts_, row + 1,
                                          header_.nchans, 1.0f, weights)) return false;
        std::copy(weights.begin(), weights.end(), h_weights);
    }
    if (enable_overlap_reuse_ && delay_samples_ > 0) {
        overlap_buffer_.assign(dst + span.valid_samples * bytes_per_sample_, dst + span.padded_samples * bytes_per_sample_);
    }
    last_gulp_idx_ = gulp_idx;
    return true;
}

bool RawReader::read_subint_calibration(size_t absolute, std::vector<float>& weights,
                                        std::vector<float>& scales, std::vector<float>& offsets) {
    const size_t nch = header_.nchans, npol = header_.npol;
    weights.assign(nch, 1.0f);
    scales.assign(npol * nch, 1.0f);
    offsets.assign(npol * nch, 0.0f);
    if (header_.file_type == FileType::PSRFITS && native_cache_) {
        native_cache_->copy_calibration(absolute / header_.samppersubint, weights, scales, offsets);
    } else if (header_.file_type == FileType::PSRFITS) {
        long row = absolute / header_.samppersubint + 1;
        if (col_freq_ && frequency_row_ != row && !header_.fchannel.empty()) {
            std::vector<float> frequencies;
            if (!read_calibration_fast(fits_ptr_, col_freq_, row, nch, 0.0f, frequencies)) return false;
            for (size_t ch = 0; ch < nch; ++ch) {
                if (std::abs(frequencies[ch] - header_.fchannel[ch]) > 1e-3) {
                    std::cerr << "[RawReader] Time-varying DAT_FREQ is not supported\n";
                    return false;
                }
            }
            frequency_row_ = row;
        }
        if (!read_calibration_fast(fits_ptr_, col_wts_, row, nch, 1.0f, weights) ||
            !read_calibration_fast(fits_ptr_, col_scl_, row, npol * nch, 1.0f, scales) ||
            !read_calibration_fast(fits_ptr_, col_offs_, row, npol * nch, 0.0f, offsets)) {
            std::cerr << "[RawReader] Invalid calibration columns at row " << row << '\n'; return false;
        }
        if (cache_writer_) cache_writer_->record_calibration(row - 1, weights, scales, offsets);
    }
    if (std::any_of(weights.begin(), weights.end(), [](float w) { return w < 0.0f; })) {
        std::cerr << "[RawReader] Negative DAT_WTS\n";
        return false;
    }
    return true;
}

/* Compute the same single-precision coefficients as the host uint8 path.
   Only per-SUBINT calibration is done on the CPU; the GPU expands DATA. */
static void fits_u8_coefficients(size_t nch, int planes, double zero_offset,
                                 const std::vector<float>& weights, const std::vector<float>& scales,
                                 const std::vector<float>& offsets, float* coeff) {
    float* a = coeff;
    float* b = coeff + nch;
    float* c = coeff + 2 * nch;
    for (size_t ch = 0; ch < nch; ++ch) {
        const float w = weights[ch];
        a[ch] = b[ch] = c[ch] = 0.0f;
        if (!(w > 0.0f)) continue;
        const float s0 = scales[ch], o0 = offsets[ch];
        a[ch] = s0 * w;
        if (planes == 2) {
            const float s1 = scales[nch + ch], o1 = offsets[nch + ch];
            b[ch] = s1 * w;
            c[ch] = ((o0 - zero_offset * s0) + (o1 - zero_offset * s1)) * w;
        } else {
            c[ch] = (o0 - zero_offset * s0) * w;
        }
    }
    std::copy(weights.begin(), weights.end(), coeff + 3 * nch);
}

bool RawReader::supports_fits_u8() const {
    return header_.file_type == FileType::PSRFITS && header_.nbits == 8 && !header_.signed_samples;
}

FitsU8Layout RawReader::fits_u8_layout(size_t gulp_idx) const {
    const int planes = (header_.pol_type == "AABB" || header_.pol_type == "AABBCRCI") ? 2 : 1;
    return {header_.nchans, header_.npol, planes, header_.samppersubint,
            int((header_.sample_offset + spans_[gulp_idx].sample_start) % header_.samppersubint)};
}

bool RawReader::read_fits_u8_gulp(size_t gulp_idx, uint8_t* raw, std::vector<float>& coefficients) {
    if (!supports_fits_u8() || !raw || gulp_idx >= spans_.size()) return false;
    const auto& span = spans_[gulp_idx];
    const auto layout = fits_u8_layout(gulp_idx);
    const size_t avail = std::min(span.padded_samples, header_.nsamples - span.sample_start);
    const size_t stride = size_t(4) * layout.nchans;
    coefficients.resize(((layout.first_sample + avail - 1) / layout.nsblk + 1) * stride);
    std::vector<float> weights, scales, offsets;
    for (size_t done = 0, row = 0; done < avail; ++row) {
        const size_t absolute = header_.sample_offset + span.sample_start + done;
        const size_t take = std::min(avail - done, size_t(layout.nsblk) - absolute % layout.nsblk);
        if (!read_raw_span(span.sample_start + done, take, raw + done * bytes_per_sample_) ||
            !read_subint_calibration(absolute, weights, scales, offsets)) return false;
        fits_u8_coefficients(layout.nchans, layout.planes, header_.zero_offset,
                             weights, scales, offsets, coefficients.data() + row * stride);
        done += take;
    }
    return true;
}

bool RawReader::read_stokes_span(size_t start, size_t count, float* dst, uint8_t* valid) {
    const size_t nch = header_.nchans, npol = header_.npol;
    size_t avail = start < header_.nsamples ? std::min(count, header_.nsamples - start) : 0;
    if (avail < count) {
        std::fill(dst + avail * nch, dst + count * nch, 0.0f);
        if (valid) std::fill(valid + avail * nch, valid + count * nch, 0);
    }
    // SIGPROC intensity has no row calibration. Read native float32 directly,
    // preserving finite bits (including negative zero) and avoiding a copy.
    if (header_.file_type == FileType::FILTERBANK && header_.nbits == 32 && npol == 1) {
        if (!read_raw_span(start, avail, reinterpret_cast<uint8_t*>(dst))) return false;
        int bad = 0;
        const bool cache = header_.stokes_cache;
        const size_t elements = avail * nch;
        #pragma omp parallel for simd schedule(static) reduction(|:bad)
        for (size_t i = 0; i < elements; ++i) {
            float value = dst[i];
            bool masked = cache && std::isnan(value);
            bad |= !std::isfinite(value) && !masked;
            if (masked) dst[i] = 0.0f;
            if (valid) valid[i] = masked ? 0 : 1;
        }
        if (bad) std::cerr << "[RawReader] Nonfinite float32 input (only marked cache NaNs encode invalid data)\n";
        return bad == 0;
    }
    size_t done = 0;
    while (done < avail) {
        size_t absolute = header_.sample_offset + start + done;
        size_t take = header_.file_type == FileType::PSRFITS
            ? std::min(avail - done, static_cast<size_t>(header_.samppersubint) - absolute % header_.samppersubint)
            : avail - done;
        raw_workspace_.resize(take * bytes_per_sample_);
        if (!read_raw_span(start + done, take, raw_workspace_.data())) return false;
        std::vector<float> weights, scales, offsets;
        if (!read_subint_calibration(absolute, weights, scales, offsets)) return false;
        int planes = (header_.pol_type == "AABB" || header_.pol_type == "AABBCRCI") ? 2 : 1;

        if (header_.nbits == 2 && nch % 4 == 0) {
            // A calibration row has only four possible values per channel and plane.
            std::vector<float> lookup(static_cast<size_t>(planes) * nch * 4);
            for (size_t pol = 0; pol < static_cast<size_t>(planes); ++pol) {
                for (size_t ch = 0; ch < nch; ++ch) {
                    const size_t cal = pol * nch + ch;
                    for (int code = 0; code < 4; ++code) {
                        const float term = ((float(code) - header_.zero_offset) * scales[cal] + offsets[cal]) * weights[ch];
                        lookup[4 * cal + code] = weights[ch] > 0.0f ? (pol == 0 ? 0.0f + term : term) : 0.0f;
                    }
                }
            }
            const bool lsb_first = header_.file_type == FileType::FILTERBANK;
            const size_t plane_bytes = nch / 4;
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < take; ++t) {
                const uint8_t* first = raw_workspace_.data() + t * npol * plane_bytes;
                float* dst_row = dst + (done + t) * nch;
                for (size_t byte = 0; byte < plane_bytes; ++byte) {
                    const unsigned a = first[byte];
                    const unsigned b = planes == 2 ? first[byte + plane_bytes] : 0;
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        const size_t ch = byte * 4 + lane;
                        const unsigned shift = lsb_first ? 2 * lane : 6 - 2 * lane;
                        const float value = lookup[4 * ch + ((a >> shift) & 3)];
                        dst_row[ch] = planes == 2 ? value + lookup[4 * (nch + ch) + ((b >> shift) & 3)] : value;
                    }
                }
                if (valid) {
                    uint8_t* val_row = valid + (done + t) * nch;
                    #pragma omp simd
                    for (size_t ch = 0; ch < nch; ++ch) val_row[ch] = weights[ch] > 0.0f;
                }
            }
        } else if (header_.nbits == 8 && !header_.signed_samples) {
            std::vector<float> coefficients(4 * nch);
            fits_u8_coefficients(nch, planes, header_.zero_offset, weights, scales, offsets,
                                 coefficients.data());
            const float* coeff_A = coefficients.data();
            const float* coeff_B = coeff_A + nch;
            const float* coeff_C = coeff_B + nch;
            if (planes == 2) {
                #pragma omp parallel for schedule(static)
                for (size_t t = 0; t < take; ++t) {
                    const uint8_t* r_p0 = raw_workspace_.data() + (t * npol + 0) * nch;
                    const uint8_t* r_p1 = raw_workspace_.data() + (t * npol + 1) * nch;
                    float* dst_row = dst + (done + t) * nch;
                    uint8_t* val_row = valid ? (valid + (done + t) * nch) : nullptr;
                    #pragma omp simd
                    for (size_t ch = 0; ch < nch; ++ch) {
                        float v = (float)r_p0[ch] * coeff_A[ch] + (float)r_p1[ch] * coeff_B[ch] + coeff_C[ch];
                        dst_row[ch] = (weights[ch] > 0.0f) ? v : 0.0f;
                        if (val_row) val_row[ch] = (weights[ch] > 0.0f) ? 1 : 0;
                    }
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (size_t t = 0; t < take; ++t) {
                    const uint8_t* r_p0 = raw_workspace_.data() + (t * npol + 0) * nch;
                    float* dst_row = dst + (done + t) * nch;
                    uint8_t* val_row = valid ? (valid + (done + t) * nch) : nullptr;
                    #pragma omp simd
                    for (size_t ch = 0; ch < nch; ++ch) {
                        float v = (float)r_p0[ch] * coeff_A[ch] + coeff_C[ch];
                        dst_row[ch] = (weights[ch] > 0.0f) ? v : 0.0f;
                        if (val_row) val_row[ch] = (weights[ch] > 0.0f) ? 1 : 0;
                    }
                }
            }
        } else {
            // General path for other bit depths
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < take; ++t) {
                float* dst_row = dst + (done + t) * nch;
                uint8_t* val_row = valid ? (valid + (done + t) * nch) : nullptr;
                for (size_t ch = 0; ch < nch; ++ch) {
                    if (weights[ch] <= 0.0f) {
                        dst_row[ch] = 0.0f;
                        if (val_row) val_row[ch] = 0;
                        continue;
                    }
                    float value = 0.0f;
                    for (int pol = 0; pol < planes; ++pol) {
                        size_t cal = static_cast<size_t>(pol) * nch + ch;
                        float sample = raw_value(raw_workspace_.data(), (t * npol + pol) * nch + ch, header_);
                        value += ((sample - header_.zero_offset) * scales[cal] + offsets[cal]) * weights[ch];
                    }
                    dst_row[ch] = value;
                    if (val_row) val_row[ch] = 1;
                }
            }
        }
        if (!std::all_of(dst + done * nch, dst + (done + take) * nch,
                         [](float v) { return std::isfinite(v); })) {
            std::cerr << "[RawReader] Nonfinite calibrated intensity\n";
            return false;
        }
        done += take;
    }
    return true;
}

bool RawReader::read_stokes_gulp(size_t gulp_idx, float* dst, uint8_t* valid) {
    if (!dst || gulp_idx >= spans_.size()) return false;
    const auto& span = spans_[gulp_idx];
    size_t nch = header_.nchans;
    /* The RFI reader has no raw delay overlap and does not need validity
       when the calibrated samples are consumed directly. Avoid writing
       one validity byte per sample just to discard it. */
    if (!valid && (!enable_overlap_reuse_ || delay_samples_ == 0)) {
        last_stokes_gulp_ = static_cast<size_t>(-1);
        return read_stokes_span(span.sample_start, span.padded_samples, dst, nullptr);
    }
    bool reuse = enable_overlap_reuse_ && gulp_idx > 0 && last_stokes_gulp_ == gulp_idx - 1 &&
        delay_samples_ > 0 && stokes_overlap_.size() == delay_samples_ * nch;
    size_t reused = reuse ? delay_samples_ : 0;
    if (reuse) {
        std::copy(stokes_overlap_.begin(), stokes_overlap_.end(), dst);
        if (valid) std::copy(valid_overlap_.begin(), valid_overlap_.end(), valid);
    }
    // Keep validity even when the caller omits it so subsequent reuse is identical.
    std::vector<uint8_t> scratch;
    if (!valid) { scratch.resize(span.padded_samples * nch); valid = scratch.data(); }
    if (reuse) std::copy(valid_overlap_.begin(), valid_overlap_.end(), valid);
    if (!read_stokes_span(span.sample_start + reused, span.padded_samples - reused,
                          dst + reused * nch, valid + reused * nch)) {
        stokes_overlap_.clear(); valid_overlap_.clear(); last_stokes_gulp_ = static_cast<size_t>(-1); return false;
    }
    if (enable_overlap_reuse_ && delay_samples_ > 0) {
        stokes_overlap_.assign(dst + span.valid_samples * nch, dst + span.padded_samples * nch);
        valid_overlap_.assign(valid + span.valid_samples * nch, valid + span.padded_samples * nch);
    }
    last_stokes_gulp_ = gulp_idx;
    return true;
}
