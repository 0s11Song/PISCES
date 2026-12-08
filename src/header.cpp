#include "header.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <sys/stat.h>
#include <limits>
#include <cmath>
#include <algorithm>

std::string get_telescope_name_from_id(int telescope_id) {
    switch (telescope_id) {
        case 0:  return "Fake";
        case 1:  return "Arecibo";
        case 2:  return "Ooty";
        case 3:  return "Nancay";
        case 4:  return "Parkes";
        case 5:  return "Jodrell";
        case 6:  return "GBT";
        case 7:  return "GMRT";
        case 8:  return "Effelsberg";
        case 9:  return "ATA";
        case 10: return "SRT";
        case 11: return "LOFAR";
        case 12: return "VLA";
        case 20: return "CHIME";
        case 21: return "FAST";
        case 64: return "MeerKAT";
        case 65: return "KAT-7";
        default: return "Unknown";
    }
}

std::string sigproc_radec_to_string(double val, bool is_ra) {
    double sign = (val < 0.0) ? -1.0 : 1.0;
    val = std::abs(val);

    double integral = std::floor(val);
    double fractional = val - integral;

    int deg_or_hr = static_cast<int>(integral / 10000.0);
    int min = static_cast<int>((integral - deg_or_hr * 10000.0) / 100.0);
    double sec = (integral - deg_or_hr * 10000.0 - min * 100.0) + fractional;

    char buf[64];
    if (is_ra) {
        snprintf(buf, sizeof(buf), "%02d:%02d:%07.4f", deg_or_hr, min, sec);
    } else {
        snprintf(buf, sizeof(buf), "%c%02d:%02d:%07.4f", (sign < 0.0 ? '-' : '+'), deg_or_hr, min, sec);
    }
    return std::string(buf);
}

static inline std::string extract_basename(const std::string& path) {
    size_t last_slash = path.find_last_of("/");
    std::string filename = (last_slash == std::string::npos) ? path : path.substr(last_slash + 1);
    size_t last_dot = filename.find_last_of('.');
    if (last_dot != std::string::npos) {
        return filename.substr(0, last_dot);
    }
    return filename;
}

static inline size_t get_file_size(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) == 0) {
        return st.st_size;
    }
    return 0;
}

static std::string read_string(std::ifstream& in) {
    uint32_t len = 0;
    if (!in.read(reinterpret_cast<char*>(&len), 4)) return "";
    if (len <= 0 || len > 1024) return "";
    std::string str(len, '\0');
    if (!in.read(&str[0], len)) return "";
    return str;
}

bool read_filterbank_header(const std::string& filename, ObsHeader& header) {
    header = ObsHeader();
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "[Header] Error: Cannot open file " << filename << std::endl;
        return false;
    }

    std::string first_key = read_string(in);
    if (first_key != "HEADER_START") {
        std::cerr << "[Header] Error: " << filename << " is not a Sigproc filterbank file." << std::endl;
        return false;
    }

    header.filename = filename;
    header.basename = extract_basename(filename);
    header.file_type = FileType::FILTERBANK;

    int telescope_id = -1;
    double src_raj = 0.0, src_dej = 0.0;
    bool have_ra = false, have_dec = false, header_end = false;
    bool cache_count_present = false, cache_ra_present = false, cache_dec_present = false, cache_telescope_present = false;
    size_t cache_count = 0;
    std::string cache_ra, cache_dec, cache_telescope;

    while (in.good()) {
        std::string key = read_string(in);
        if (key == "HEADER_END") { header_end = true; break; }
        if (key.empty()) return false;

        if (key == "source_name" || key == "rawdatafile") {
            std::string val = read_string(in);
            if (key == "source_name") header.source_name = val;
            else header.stokes_cache = val == "PISCES_STOKES_CACHE_V1";
        } else if (key == "pisces_telescope" || key == "pisces_ra" || key == "pisces_dec" || key == "pisces_nsamples") {
            if (!header.stokes_cache) return false;
            std::string value = read_string(in);
            if (key == "pisces_telescope") { cache_telescope = value; cache_telescope_present = true; }
            else if (key == "pisces_ra") { cache_ra = value; cache_ra_present = true; }
            else if (key == "pisces_dec") { cache_dec = value; cache_dec_present = true; }
            else {
                if (value.empty()) return false;
                size_t parsed = 0;
                for (char digit : value) {
                    if (digit < '0' || digit > '9' || parsed > (std::numeric_limits<size_t>::max() - (digit - '0')) / 10) return false;
                    parsed = parsed * 10 + (digit - '0');
                }
                if (!parsed) return false;
                cache_count = parsed; cache_count_present = true;
            }
        } else if (key == "telescope_id") {
            in.read(reinterpret_cast<char*>(&telescope_id), 4);
        } else if (key == "src_raj") {
            in.read(reinterpret_cast<char*>(&src_raj), 8); have_ra = true;
        } else if (key == "src_dej") {
            in.read(reinterpret_cast<char*>(&src_dej), 8); have_dec = true;
        } else if (key == "tstart") {
            in.read(reinterpret_cast<char*>(&header.tstart_mjd), 8);
        } else if (key == "tsamp") {
            in.read(reinterpret_cast<char*>(&header.tsamp), 8);
        } else if (key == "nbits") {
            in.read(reinterpret_cast<char*>(&header.nbits), 4);
        } else if (key == "nsamples") {
            int count = 0;
            in.read(reinterpret_cast<char*>(&count), 4);
            // SIGPROC nsamples is a legacy field and can be stale after appending.
            // The payload length determines the count for ordinary filterbanks.
        } else if (key == "refdm") {
            in.read(reinterpret_cast<char*>(&header.refdm), 8);
        } else if (key == "fch1") {
            in.read(reinterpret_cast<char*>(&header.fch1), 8);
        } else if (key == "foff") {
            in.read(reinterpret_cast<char*>(&header.df), 8);
        } else if (key == "nchans") {
            in.read(reinterpret_cast<char*>(&header.nchans), 4);
        } else if (key == "nifs") {
            in.read(reinterpret_cast<char*>(&header.nifs), 4);
            header.npol = header.nifs;
        } else if (key == "signed") {
            char signed_value = 0;
            in.read(&signed_value, 1);
            header.signed_samples = signed_value != 0;
        } else {
            if (key == "data_type" || key == "machine_id" || key == "barycentric" || key == "pulsarcentric" ||
                key == "nbeams" || key == "ibeam") {
                int dummy = 0;
                in.read(reinterpret_cast<char*>(&dummy), 4);
            } else if (key == "az_start" || key == "za_start" || key == "period") {
                double dummy = 0.0;
                in.read(reinterpret_cast<char*>(&dummy), 8);
            } else {
                std::cerr << "[Header] Unsupported Sigproc key: " << key << std::endl;
                return false;
            }
        }
    }

    if (!header_end || !in.good() || header.nchans <= 0 || header.npol != 1 ||
        !std::isfinite(header.tsamp) || header.tsamp <= 0.0 ||
        !std::isfinite(header.tstart_mjd) || header.tstart_mjd <= 0.0 ||
        !std::isfinite(header.refdm) ||
        !std::isfinite(header.df) || header.df == 0.0 || !std::isfinite(header.fch1)) {
        std::cerr << "[Header] Invalid/incomplete filterbank metadata; nifs must be 1\n";
        return false;
    }
    if ((cache_count_present || cache_ra_present || cache_dec_present || cache_telescope_present) && !header.stokes_cache) return false;
    if (header.nbits != 1 && header.nbits != 2 && header.nbits != 4 &&
        header.nbits != 8 && header.nbits != 16 && header.nbits != 32) return false;
    if (header.stokes_cache && header.nbits != 32) return false;
    size_t spectrum_bits = static_cast<size_t>(header.nchans) * header.nbits;
    if (spectrum_bits % 8) return false;
    header.header_bytes = static_cast<size_t>(in.tellg());
    header.telescope = get_telescope_name_from_id(telescope_id);
    header.ra_str = have_ra ? sigproc_radec_to_string(src_raj, true) : "Unknown";
    header.dec_str = have_dec ? sigproc_radec_to_string(src_dej, false) : "Unknown";
    if (cache_telescope_present) header.telescope = cache_telescope;
    if (cache_ra_present) header.ra_str = cache_ra;
    if (cache_dec_present) header.dec_str = cache_dec;

    size_t file_size = get_file_size(filename);
    if (header.stokes_cache) {
        if (!cache_count_present || !cache_ra_present || !cache_dec_present || !cache_telescope_present || spectrum_bits / 8 == 0 ||
            cache_count > (std::numeric_limits<size_t>::max() - header.header_bytes) / (spectrum_bits / 8) ||
            file_size != header.header_bytes + cache_count * (spectrum_bits / 8)) return false;
        header.nsamples = cache_count;
    } else {
        if (file_size <= header.header_bytes) return false;
        header.nsamples = (file_size - header.header_bytes) / (spectrum_bits / 8);
    }

    if (header.nsamples == 0) return false;
    if (header.nbits == 8) header.data_type = header.signed_samples ? RawDataType::INT8 : RawDataType::UINT8;
    else if (header.nbits == 16) header.data_type = header.signed_samples ? RawDataType::INT16 : RawDataType::UINT16;
    else if (header.nbits == 32) header.data_type = RawDataType::FLOAT32;
    else header.data_type = RawDataType::UINT8;

    header.fchannel.resize(header.nchans);
    for (int i = 0; i < header.nchans; ++i) {
        header.fchannel[i] = header.fch1 + i * header.df;
    }

    header.fmin = std::min(header.fchannel.front(), header.fchannel.back());
    header.fmax = std::max(header.fchannel.front(), header.fchannel.back());
    if (header.fmin <= 0.0 || !std::isfinite(header.fmin) || !std::isfinite(header.fmax)) return false;
    header.bandwidth = std::abs(header.df) * header.nchans;
    header.ascending = (header.df > 0.0);
    header.descending = (header.df < 0.0);

    return true;
}

namespace {
bool fits_optional_string(fitsfile* fp, const char* key, std::string& value) {
    char buf[FLEN_VALUE]; int status = 0;
    fits_read_key(fp, TSTRING, const_cast<char*>(key), buf, nullptr, &status);
    if (status == KEY_NO_EXIST) return true;
    if (status) return false;
    value = buf;
    return true;
}
}

bool read_psrfits_header(const std::string& filename, ObsHeader& header) {
    header = ObsHeader();
    fitsfile* fp = nullptr;
    int status = 0;
    fits_open_file(&fp, filename.c_str(), READONLY, &status);
    if (status) return false;
    auto fail = [&]() { int close_status = 0; fits_close_file(fp, &close_status); return false; };
    header.filename = filename;
    header.basename = extract_basename(filename);
    header.file_type = FileType::PSRFITS;
    if (!fits_optional_string(fp, "SRC_NAME", header.source_name) ||
        !fits_optional_string(fp, "TELESCOP", header.telescope) ||
        !fits_optional_string(fp, "INSTRUME", header.instrument) ||
        !fits_optional_string(fp, "OBSERVER", header.observer) ||
        !fits_optional_string(fp, "RA", header.ra_str) ||
        !fits_optional_string(fp, "DEC", header.dec_str)) return fail();
    int imjd = 0;
    double smjd = 0.0, offs = 0.0;
    fits_read_key(fp, TINT, const_cast<char*>("STT_IMJD"), &imjd, nullptr, &status);
    fits_read_key(fp, TDOUBLE, const_cast<char*>("STT_SMJD"), &smjd, nullptr, &status);
    fits_read_key(fp, TDOUBLE, const_cast<char*>("STT_OFFS"), &offs, nullptr, &status);
    if (status) return fail();
    header.tstart_mjd = imjd + (smjd + offs) / SECPERDAY;
    fits_movnam_hdu(fp, BINARY_TBL, const_cast<char*>("SUBINT"), 0, &status);
    fits_read_key(fp, TINT, const_cast<char*>("NAXIS2"), &header.nsubint, nullptr, &status);
    fits_read_key(fp, TINT, const_cast<char*>("NSBLK"), &header.samppersubint, nullptr, &status);
    fits_read_key(fp, TDOUBLE, const_cast<char*>("TBIN"), &header.tsamp, nullptr, &status);
    fits_read_key(fp, TINT, const_cast<char*>("NCHAN"), &header.nchans, nullptr, &status);
    fits_read_key(fp, TDOUBLE, const_cast<char*>("CHAN_BW"), &header.df, nullptr, &status);
    fits_read_key(fp, TINT, const_cast<char*>("NPOL"), &header.npol, nullptr, &status);
    fits_read_key(fp, TINT, const_cast<char*>("NBITS"), &header.nbits, nullptr, &status);
    if (status || header.nsubint <= 0 || header.samppersubint <= 0 ||
        header.nchans <= 0 || header.npol <= 0 || !std::isfinite(header.tsamp) ||
        header.tsamp <= 0.0 || !std::isfinite(header.df) || header.df == 0.0 ||
        !std::isfinite(header.tstart_mjd) || header.tstart_mjd <= 0.0) return fail();
    if (header.nbits != 1 && header.nbits != 2 && header.nbits != 4 &&
        header.nbits != 8 && header.nbits != 16 && header.nbits != 32) return fail();
    header.nifs = header.npol;
    header.nsamples = static_cast<size_t>(header.nsubint) * header.samppersubint;
    // STT is the observation epoch, while a split file can start at a later SUBINT.
    // A continuous .dat cannot represent dropped SUBINTs without explicit gap handling.
    int offset_col = 0, offset_status = 0;
    fits_get_colnum(fp, CASEINSEN, const_cast<char*>("OFFS_SUB"), &offset_col, &offset_status);
    if (offset_status != 0 && offset_status != COL_NOT_FOUND) return fail();
    if (offset_col) {
        std::vector<double> centers(header.nsubint);
        int nulls = 0;
        fits_read_col(fp, TDOUBLE, offset_col, 1, 1, header.nsubint, nullptr,
                      centers.data(), &nulls, &status);
        double row_duration = header.samppersubint * header.tsamp;
        if (status || nulls) return fail();
        for (int row = 0; row < header.nsubint; ++row) {
            if (!std::isfinite(centers[row]) ||
                std::abs(centers[row] - centers[0] - row * row_duration) >
                    std::max(1e-7, header.tsamp * 1e-3)) {
                std::cerr << "[Header] Discontinuous SUBINT times require explicit gap handling\n";
                return fail();
            }
        }
        header.tstart_mjd += (centers[0] - row_duration / 2.0) / SECPERDAY;
    }
    header.pol_type = header.npol == 1 ? "INTEN" : "";
    if (!fits_optional_string(fp, "POL_TYPE", header.pol_type)) return fail();
    header.pol_type.erase(std::remove_if(header.pol_type.begin(), header.pol_type.end(),
        [](unsigned char c) { return std::isspace(c); }), header.pol_type.end());
    std::transform(header.pol_type.begin(), header.pol_type.end(), header.pol_type.begin(),
        [](unsigned char c) { return std::toupper(c); });
    if (header.pol_type == "I") header.pol_type = "INTEN";
    int optional_status = 0;
    fits_read_key(fp, TDOUBLE, const_cast<char*>("ZERO_OFF"), &header.zero_offset, nullptr, &optional_status);
    if (optional_status != 0 && optional_status != KEY_NO_EXIST) return fail();
    if (!std::isfinite(header.zero_offset)) return fail();
    int col = 0, anynull = 0;
    fits_get_colnum(fp, CASEINSEN, const_cast<char*>("DAT_FREQ"), &col, &status);
    header.fchannel.resize(header.nchans);
    if (!status) fits_read_col(fp, TDOUBLE, col, 1, 1, header.nchans, nullptr,
                              header.fchannel.data(), &anynull, &status);
    if (status || anynull) return fail();
    for (int ch = 0; ch < header.nchans; ++ch) {
        if (!std::isfinite(header.fchannel[ch]) || header.fchannel[ch] <= 0.0) return fail();
        if (ch && std::abs(header.fchannel[ch] - header.fchannel[ch-1] - header.df) >
            std::max(1e-4, std::abs(header.df) * 1e-3)) {
            std::cerr << "[Header] Nonuniform DAT_FREQ is not supported by subband/PFD metadata\n";
            return fail();
        }
    }
    header.fch1 = header.fchannel.front();
    header.fmin = *std::min_element(header.fchannel.begin(), header.fchannel.end());
    header.fmax = *std::max_element(header.fchannel.begin(), header.fchannel.end());
    header.bandwidth = std::abs(header.df) * header.nchans;
    header.ascending = header.df > 0.0;
    header.descending = header.df < 0.0;
    header.data_type = header.nbits == 32 ? RawDataType::FLOAT32 :
                       header.nbits == 16 ? RawDataType::INT16 : RawDataType::UINT8;
    int close_status = 0;
    fits_close_file(fp, &close_status);
    return close_status == 0;
}

bool read_header(const std::string& filename, ObsHeader& header) {
    size_t dot = filename.find_last_of('.');
    std::string ext = (dot == std::string::npos) ? "" : filename.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == ".fil") {
        return read_filterbank_header(filename, header);
    } else if (ext == ".fits" || ext == ".sf") {
        return read_psrfits_header(filename, header);
    } else {
        if (read_filterbank_header(filename, header)) return true;
        return read_psrfits_header(filename, header);
    }
}

void ObsHeader::print() const {
    std::cout << "=================== Observation Metadata ===================" << std::endl;
    std::cout << "File:            " << filename << std::endl;
    std::cout << "Type:            " << (file_type == FileType::FILTERBANK ? "Filterbank (.fil)" : "PSRFITS (.fits)") << std::endl;
    std::cout << "Source:          " << source_name << std::endl;
    std::cout << "Telescope:       " << telescope << " | Instrument: " << instrument << std::endl;
    std::cout << "RA:              " << ra_str << " | DEC: " << dec_str << std::endl;
    std::cout << std::fixed << std::setprecision(10);
    std::cout << "Epoch (MJD):     " << tstart_mjd << std::endl;
    std::cout << std::setprecision(8);
    std::cout << "Sample Time:     " << tsamp << " s (" << (tsamp * 1e6) << " us)" << std::endl;
    std::cout << "Total Samples:   " << nsamples << " (" << (nsamples * tsamp) << " s)" << std::endl;
    std::cout << "Channels:        " << nchans << " x " << nbits << "-bit (" << raw_data_type_to_string(data_type) << ")" << std::endl;
    std::cout << "Polarizations:   " << npol << std::endl;
    std::cout << "Channel Width:   " << df << " MHz" << std::endl;
    std::cout << "Frequency Range: " << fmin << " - " << fmax << " MHz (BW: " << bandwidth << " MHz)" << std::endl;
    std::cout << "Channel Order:   " << (ascending ? "Ascending (Low->High)" : "Descending (High->Low)") << std::endl;
    std::cout << "============================================================" << std::endl;
}

void select_time_window(ObsHeader& h, const std::string& window) {
    const auto colon = window.find(':');
    if (colon == std::string::npos) throw std::runtime_error("--T expects start:end fractions");
    const auto left = window.substr(0, colon), right = window.substr(colon + 1);
    size_t used_left = 0, used_right = 0;
    const double first = std::stod(left, &used_left), last = std::stod(right, &used_right);
    if (used_left != left.size() || used_right != right.size() ||
        !std::isfinite(first) || !std::isfinite(last) || first < 0 || first >= last || last > 1)
        throw std::runtime_error("--T requires 0 <= start < end <= 1");
    const size_t start = std::min(h.nsamples, static_cast<size_t>(std::floor(h.nsamples * first)));
    const size_t stop = std::min(h.nsamples, static_cast<size_t>(std::ceil(h.nsamples * last)));
    if (stop <= start) throw std::runtime_error("--T contains no samples");
    h.sample_offset += start;
    h.nsamples = stop - start;
    h.tstart_mjd += start * h.tsamp / 86400.;
    std::cout << "Time window " << window << ": raw samples [" << start << ", " << stop
              << "); start offset=" << std::setprecision(12) << start * h.tsamp << " s\n";
}
