#pragma once

#include "common.h"
#include <fitsio.h>

struct ObsHeader {
    std::string filename;
    std::string basename;
    FileType file_type = FileType::UNKNOWN;
    RawDataType data_type = RawDataType::UINT8;

    std::string source_name = "Unknown";
    std::string ra_str = "Unknown";
    std::string dec_str = "Unknown";
    std::string pol_type = "INTEN";
    double zero_offset = 0.0;
    double refdm = 0.0;             // DM already removed from the input; metadata only
    bool signed_samples = false;
    // Internal calibrated intensity cache: only this marker permits NaN masks.
    bool stokes_cache = false;
    std::string telescope = "Unknown";
    std::string instrument = "Unknown";
    std::string observer = "Unknown";

    double tstart_mjd = 0.0;
    double tsamp = 0.0;             // Sample time in seconds
    size_t sample_offset = 0;       // Physical raw-file origin of the selected window
    size_t nsamples = 0;            // Total samples
    int nchans = 0;                 // Number of frequency channels
    int nbits = 8;                  // Bits per sample
    int npol = 1;                   // Number of polarizations
    int nifs = 1;

    double fch1 = 0.0;              // Frequency of first channel (MHz)
    double df = 0.0;                // Channel bandwidth (MHz, signed)
    double fmin = 0.0;              // Minimum frequency across band (MHz)
    double fmax = 0.0;              // Maximum frequency across band (MHz)
    double bandwidth = 0.0;         // Total bandwidth (MHz)
    bool ascending = false;         // True if ch 0 is low frequency
    bool descending = false;        // True if ch 0 is high frequency
    std::vector<double> fchannel;   // Per-channel center frequency in order

    // Filterbank specific
    size_t header_bytes = 0;        // Byte offset where data begins

    // PSRFITS specific
    int samppersubint = 0;          // NSBLK
    int nsubint = 0;                // NAXIS2
    size_t bytes_per_subint = 0;

    void print() const;
};

// Functions to read headers
bool read_header(const std::string& filename, ObsHeader& header);
bool read_filterbank_header(const std::string& filename, ObsHeader& header);
bool read_psrfits_header(const std::string& filename, ObsHeader& header);

void select_time_window(ObsHeader& header, const std::string& window);

// Helpers
std::string sigproc_radec_to_string(double val, bool is_ra);
std::string get_telescope_name_from_id(int telescope_id);

