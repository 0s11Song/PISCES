#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

// GULP fold_GPU.py: lowest-power contiguous half-profile, Gaussian AD test.
inline double fold_offpulse_ad(const std::vector<double>& profile) {
    const int bins = profile.size(), half = bins / 2;
    if (half < 2) return 0.;
    double sum = std::accumulate(profile.begin(), profile.begin() + half, 0.);
    double minimum = sum;
    int start = 0;
    for (int bin = 0; bin < bins; ++bin) {
        sum -= profile[bin];
        sum += profile[(bin + half) % bins];
        if (sum < minimum) { minimum = sum; start = bin + 1; }
    }
    std::vector<double> offpulse(half);
    for (int bin = 0; bin < half; ++bin) offpulse[bin] = profile[(start + bin) % bins];
    std::sort(offpulse.begin(), offpulse.end());
    const double mean = std::accumulate(offpulse.begin(), offpulse.end(), 0.) / half;
    double variance = 0.;
    for (double value : offpulse) variance += (value - mean) * (value - mean);
    const double deviation = std::sqrt(variance / half);
    if (deviation <= 0. || !std::isfinite(deviation)) return 0.;
    auto cdf = [&](double value) {
        return std::clamp(.5 * (1. + std::erf((value - mean) / deviation / std::sqrt(2.))),
                          1e-15, 1. - 1e-15);
    };
    double statistic = 0.;
    for (int bin = 0; bin < half; ++bin)
        statistic += (2. * bin + 1.) * (std::log(cdf(offpulse[bin])) +
                                       std::log1p(-cdf(offpulse[half - 1 - bin])));
    statistic = (-half - statistic / half) * (1. + .75 / half + 2.25 / (half * half));
    return std::isfinite(statistic) ? statistic : 0.;
}

inline double fold_percentile(const std::vector<double>& sorted, double fraction) {
    const double position = (sorted.size() - 1) * fraction;
    const size_t lower = std::floor(position), upper = std::ceil(position);
    return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
}

// Arrays are part-major, then candidate, subband, bin/stat-field. Only this
// candidate's rejected time slices are zero-weighted, in both output streams.
inline size_t apply_fold_time_clfd(std::vector<double>& profiles, std::vector<double>& stats,
                                  int candidate, int count, int parts, int subbands,
                                  int bins, double q, bool upper_only = false) {
    if (q <= 0. || parts < 4) return 0;
    std::vector<double> statistics(parts), profile(bins);
    for (int part = 0; part < parts; ++part) {
        std::fill(profile.begin(), profile.end(), 0.);
        const size_t offset = ((size_t)part * count + candidate) * subbands * bins;
        for (int sub = 0; sub < subbands; ++sub)
            for (int bin = 0; bin < bins; ++bin) profile[bin] += profiles[offset + sub * bins + bin];
        statistics[part] = fold_offpulse_ad(profile);
    }
    auto sorted = statistics;
    std::sort(sorted.begin(), sorted.end());
    const double q1 = fold_percentile(sorted, .25), q3 = fold_percentile(sorted, .75);
    const double low = q1 - q * (q3 - q1), high = q3 + q * (q3 - q1);
    size_t removed = 0;
    for (int part = 0; part < parts; ++part) {
        if ((upper_only || statistics[part] >= low) && statistics[part] <= high) continue;
        const size_t row = ((size_t)part * count + candidate) * subbands;
        std::fill(profiles.begin() + row * bins, profiles.begin() + (row + subbands) * bins, 0.);
        std::fill(stats.begin() + row * 8, stats.begin() + (row + subbands) * 8, 0.);
        ++removed;
    }
    return removed;
}
