#include "presto_inf.h"
#include <fstream>
#include <iomanip>
#include <unistd.h>
#include <pwd.h>
#include <filesystem>

double get_telescope_beam_diameter(const std::string& telescope) {
    if (telescope == "Arecibo") return 180.0;
    if (telescope == "Parkes") return 844.0;
    if (telescope == "GBT") return 510.0;
    if (telescope == "GMRT") return 1620.0;
    if (telescope == "Effelsberg") return 540.0;
    if (telescope == "Jodrell") return 720.0;
    if (telescope == "FAST") return 180.0;
    if (telescope == "VLA") return 1800.0;
    if (telescope == "LOFAR") return 3600.0;
    if (telescope == "MeerKAT") return 360.0;
    if (telescope == "SRT") return 360.0;
    if (telescope == "Nancay") return 1320.0;
    if (telescope == "CHIME") return 1800.0;
    return 180.0;
}

static std::string get_analyzer_name() {
    const char* user = getenv("USER");
    if (user && strlen(user) > 0) return std::string(user);
    struct passwd* pw = getpwuid(getuid());
    if (pw && pw->pw_name) return std::string(pw->pw_name);
    return "pulsar_search_c";
}

bool write_presto_inf(const ObsHeader& header, double dm, int downfact, const std::string& outfile, size_t override_nsamples, bool bary) {
    if (downfact <= 0) return false;
    size_t actual_samples = (override_nsamples > 0) ? override_nsamples : header.nsamples;
    size_t num_bins = actual_samples / downfact;
    std::ofstream out(outfile);
    if (!out.is_open()) {
        std::cerr << "[PRESTO .inf] Error: Cannot open " << outfile << " for writing." << std::endl;
        return false;
    }

    
    double dt = header.tsamp * downfact;
    double beam_diam = get_telescope_beam_diameter(header.telescope);
    std::string analyzer = get_analyzer_name();

    char buf[512];

    snprintf(buf, sizeof(buf), " Data file name without suffix          =  %s\n", std::filesystem::path(outfile).stem().string().c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " Telescope used                         =  %s\n", header.telescope.c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " Instrument used                        =  %s\n", header.instrument.c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " Object being observed                  =  %s\n", header.source_name.c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " J2000 Right Ascension (hh:mm:ss.ssss)  =  %s\n", header.ra_str.c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " J2000 Declination     (dd:mm:ss.ssss)  =  %s\n", header.dec_str.c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " Data observed by                       =  %s\n", header.observer.c_str());
    out << buf;
    snprintf(buf, sizeof(buf), " Epoch of observation (MJD)             =  %.15f\n", header.tstart_mjd);
    out << buf;
    snprintf(buf, sizeof(buf), " Barycentered?           (1=yes, 0=no)  =  %d\n", bary ? 1 : 0);
    out << buf;
    snprintf(buf, sizeof(buf), " Number of bins in the time series      =  %zu\n", num_bins);
    out << buf;
    snprintf(buf, sizeof(buf), " Width of each time series bin (sec)    =  %.15e\n", dt);
    out << buf;
    snprintf(buf, sizeof(buf), " Any breaks in the data? (1=yes, 0=no)  =  0\n");
    out << buf;
    snprintf(buf, sizeof(buf), " Type of observation (EM band)          =  Radio\n");
    out << buf;
    snprintf(buf, sizeof(buf), " Beam diameter (arcsec)                 =  %.0f\n", beam_diam);
    out << buf;
    snprintf(buf, sizeof(buf), " Dispersion measure (cm-3 pc)           =  %.17g\n", dm);
    out << buf;
    snprintf(buf, sizeof(buf), " Central freq of low channel (Mhz)      =  %.05f\n", header.fmin);
    out << buf;
    snprintf(buf, sizeof(buf), " Total bandwidth (Mhz)                  =  %.05f\n", header.bandwidth);
    out << buf;
    snprintf(buf, sizeof(buf), " Number of channels                     =  %d\n", header.nchans);
    out << buf;
    snprintf(buf, sizeof(buf), " Channel bandwidth (Mhz)                =  %.15f\n", std::abs(header.df));
    out << buf;
    snprintf(buf, sizeof(buf), " Data analyzed by                       =  %s\n", analyzer.c_str());
    out << buf;

    out.flush();
    bool success = out.good();
    out.close();
    return success && !out.fail();
}

