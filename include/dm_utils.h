#pragma once

#include "common.h"

// Human-readable label only; never use it to reconstruct the scientific grid.
std::string format_dm_label(double dm, int precision = 2);
// A trial index keeps filenames unique when distinct DMs share a rounded label.
std::string format_dm_trial_suffix(size_t trial_index, double dm, int precision = 2);

// Computes delay factor per channel: (D / tsamp) * (1/f^2 - 1/fref^2)
void compute_dm_delay_table(
    const std::vector<double>& fchannel,
    double tsamp,
    double fref,
    std::vector<float>& delay_table
);

// Computes INVERSE delay factor per channel for data already coherently
// dedispersed to some DM_0.  Reference frequency becomes fmin (lowest) and
// delays are: (D / tsamp) * (1/fmin^2 - 1/f^2), positive toward higher
// frequencies.  This lets the kernel subtract dispersion instead of adding it.
void compute_inverse_dm_delay_table(
    const std::vector<double>& fchannel,
    double tsamp,
    double fmin,
    std::vector<float>& delay_table
);

// Computes maximum delay across channels for a given max DM
size_t compute_max_delay_samples(
    double max_dm,
    const std::vector<float>& delay_table
);

// Computes maximum subband delay for folding
size_t compute_max_subband_delay_samples(
    double max_dm,
    const std::vector<double>& fchannel,
    double tsamp,
    int nsubbands,
    bool ascending
);

// Fixed-step DM trial generator
std::vector<double> build_fixed_dm_list(
    double dm_min,
    double dm_max,
    double dm_step
);

// Adaptive-step DM trial generator (matching PRESTO / calcDMlist.py)
std::vector<double> build_adaptive_dm_list(
    double dm_min,
    double dm_max,
    double tsamp,
    double fmin,
    double fmax,
    double df,
    double tpulse = 0.5e-3,
    double sparseness = 0.8,
    bool piecewise_uniform = false,
    bool crafts_grid = false
);

// Deduplicate DM values within tolerance
std::vector<double> deduplicate_dm_list(
    const std::vector<double>& dmlist,
    double tolerance = 1e-10
);

