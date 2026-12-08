#include "dm_utils.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <locale>

std::string format_dm_label(double dm, int precision) {
    if (!std::isfinite(dm) || dm < 0.0) throw std::runtime_error("Invalid DM label value");
    if (precision < 0 || precision > 15) throw std::runtime_error("Invalid DM precision");
    std::ostringstream label;
    label.imbue(std::locale::classic());
    label << std::fixed << std::setprecision(precision) << (dm == 0.0 ? 0.0 : dm);
    return label.str();
}

std::string format_dm_trial_suffix(size_t trial_index, double dm, int precision) {
    std::ostringstream suffix;
    suffix.imbue(std::locale::classic());
    suffix << "_trial" << std::setw(6) << std::setfill('0') << trial_index << "_DM" << format_dm_label(dm, precision);
    return suffix.str();
}

void compute_dm_delay_table(
    const std::vector<double>& fchannel,
    double tsamp,
    double fref,
    std::vector<float>& delay_table
) {
    size_t nchans = fchannel.size();
    delay_table.resize(nchans);
    double inv_fref2 = 1.0 / (fref * fref);
    double scale = DISPERSION_CONSTANT / tsamp;

    for (size_t i = 0; i < nchans; ++i) {
        double f = fchannel[i];
        double inv_f2 = 1.0 / (f * f);
        delay_table[i] = static_cast<float>(scale * (inv_f2 - inv_fref2));
    }
}

void compute_inverse_dm_delay_table(
    const std::vector<double>& fchannel,
    double tsamp,
    double fmin,
    std::vector<float>& delay_table
) {
    // For data coherently dedispersed to DM_0, the residual dispersion for
    // DM < DM_0 is negative.  To search such residual DMs with positive DM
    // trial values in the kernel (DM * delay_table[ch] >= 0), we reverse the
    // reference frequency from fmax to fmin:
    //
    //   delay[ch] = (D / tsamp) * (1/fmin^2 - 1/f_ch^2)
    //
    // This is >= 0 for all f_ch >= fmin (highest-freq channels get the
    // largest positive shift), which is the mirror image of normal
    // dedispersion.
    size_t nchans = fchannel.size();
    delay_table.resize(nchans);
    double inv_fmin2 = 1.0 / (fmin * fmin);
    double scale = DISPERSION_CONSTANT / tsamp;

    for (size_t i = 0; i < nchans; ++i) {
        double f = fchannel[i];
        double inv_f2 = 1.0 / (f * f);
        delay_table[i] = static_cast<float>(scale * (inv_fmin2 - inv_f2));
    }
}

size_t compute_max_delay_samples(
    double max_dm,
    const std::vector<float>& delay_table
) {
    if (delay_table.empty() || max_dm <= 0.0) return 0;
    float max_factor = 0.0f;
    for (float d : delay_table) {
        if (d > max_factor) max_factor = d;
    }
    return static_cast<size_t>(std::ceil(max_dm * max_factor));
}

size_t compute_max_subband_delay_samples(
    double max_dm,
    const std::vector<double>& fchannel,
    double tsamp,
    int nsubbands,
    bool ascending
) {
    if (fchannel.empty() || max_dm <= 0.0 || nsubbands <= 0) return 0;
    int nchans = static_cast<int>(fchannel.size());
    int nchanpersub = nchans / nsubbands;
    double scale = DISPERSION_CONSTANT / tsamp;
    double max_delay_sec = 0.0;

    for (int sub = 0; sub < nsubbands; ++sub) {
        int start_chan = sub * nchanpersub;
        int end_chan = (sub + 1) * nchanpersub;
        int hifreq_chan = ascending ? (end_chan - 1) : start_chan;
        double f_hi = fchannel[hifreq_chan];
        double inv_fhi2 = 1.0 / (f_hi * f_hi);

        for (int ch = start_chan; ch < end_chan; ++ch) {
            double f = fchannel[ch];
            double delay = scale * (1.0 / (f * f) - inv_fhi2);
            if (delay > max_delay_sec) {
                max_delay_sec = delay;
            }
        }
    }
    return static_cast<size_t>(std::ceil(max_dm * max_delay_sec));
}

std::vector<double> deduplicate_dm_list(
    const std::vector<double>& dmlist,
    double tolerance
) {
    std::vector<double> result;
    for (double dm : dmlist) {
        if (result.empty() || std::abs(dm - result.back()) > tolerance) {
            result.push_back(dm);
        } else {
            result.back() = dm; // Last wins
        }
    }
    return result;
}

std::vector<double> build_fixed_dm_list(
    double dm_min,
    double dm_max,
    double dm_step
) {
    if (dm_min > dm_max) std::swap(dm_min, dm_max);
    if (dm_step <= 0.0) dm_step = 1.0;

    std::vector<double> dms;
    double current = dm_min;
    while (current <= dm_max + 1e-12) {
        if (dms.size() >= 65535) throw std::runtime_error("DM grid exceeds 65535 trials");
        dms.push_back(current);
        double next = current + dm_step;
        if (!(next > current)) throw std::runtime_error("DM step does not advance the grid");
        current = next;
    }
    if (dms.empty() || dms.back() < dm_max - 1e-9) {
        dms.push_back(dm_max);
    } else {
        dms.back() = dm_max;
    }
    return deduplicate_dm_list(dms);
}

std::vector<double> build_adaptive_dm_list(
    double dm_min,
    double dm_max,
    double tsamp,
    double fmin,
    double fmax,
    double df,
    double tpulse,
    double sparseness,
    bool piecewise_uniform,
    bool crafts_grid
) {
    if (dm_min > dm_max) std::swap(dm_min, dm_max);
    if (sparseness <= 0.0) sparseness = 0.8;

    double dm_fac = DISPERSION_CONSTANT * (1.0 / (fmin * fmin) - 1.0 / (fmax * fmax));
    if (dm_fac <= 1e-30) dm_fac = 1e-30;

    double fac = 2.0 * DISPERSION_CONSTANT * std::abs(df) / (fmin * fmin * fmin);

    const double presto_dm_steps[] = {
        0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5,
        1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0,
        100.0, 200.0, 300.0
    };
    const int num_steps = sizeof(presto_dm_steps) / sizeof(presto_dm_steps[0]);

    std::vector<double> dmlist;
    double dm = dm_min;
    dmlist.push_back(dm);

    while (dm < dm_max) {
        double dt_val = std::sqrt(tsamp * tsamp + tpulse * tpulse + (fac * dm) * (fac * dm));
        double step = sparseness * dt_val / dm_fac;

        if (piecewise_uniform) {
            double allowed = presto_dm_steps[0];
            for (int i = 0; i < num_steps; ++i) {
                if (presto_dm_steps[i] <= step) {
                    allowed = presto_dm_steps[i];
                } else {
                    break;
                }
            }
            step = allowed;
        }

        if (step <= 0.0) {
            step = (dm_max - dm) / 10.0;
            if (step <= 0.0) break;
        }

        if (crafts_grid && dm >= 800.0) step *= 1.2;
        double next = dm + step;
        if (!(next > dm)) throw std::runtime_error("Adaptive DM step does not advance the grid");

        // Bisect low-DM intervals without moving the original trials below DM 800.
        if (crafts_grid && dm >= 3.0 && dm < 100.0) {
            dmlist.push_back(dm + 0.5 * (std::min(next, dm_max) - dm));
        }
        if (dmlist.size() >= 65535) throw std::runtime_error("DM grid exceeds 65535 trials");
        dm = next;
        if (dm <= dm_max) {
            dmlist.push_back(dm);
        } else {
            break;
        }
    }

    if (dmlist.empty() || dmlist.back() < dm_max) {
        dmlist.push_back(dm_max);
    }

    return deduplicate_dm_list(dmlist);
}

