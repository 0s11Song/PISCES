#pragma once
#include "header.h"
#include <array>
#include <string>
#include <vector>
#include <deque>

struct BarycentricContext {
    double tepoch = 0.0, bepoch = 0.0, avgvoverc = 0.0;
    std::string observatory;
    std::array<double, 9> bary_to_topo{}, topo_to_bary{};
};

std::array<double, 9> phase_transform(const std::vector<double>& output_mjd,
                                      const std::vector<double>& input_mjd);
std::array<double, 3> transform_spin(const std::array<double, 9>& matrix,
                                    double f, double fd, double fdd);
BarycentricContext make_barycentric_context(const ObsHeader& header, double duration);

struct BarycentricGrid {
    std::vector<double> topo_mjd, bary_mjd, velocity;
    std::string observatory;
    double avg_voverc = 0.0;
};
struct BarycentricEvent { size_t sample; int direction; };
struct BarycentricResampleResult {
    size_t output_samples = 0, inserted = 0, deleted = 0, alignment_padding = 0;
};
BarycentricGrid make_barycentric_grid(const ObsHeader& header, double duration);
std::vector<BarycentricEvent> barycentric_events(const std::vector<double>& topo_mjd,
    const std::vector<double>& bary_mjd, double dt, size_t sample_count);
// Apply the shared plan before the first DAT write. At most a 20-second
// neighbourhood plus one input chunk is retained for PRESTO insertion means.
class BarycentricStream {
public:
    BarycentricStream(size_t samples, double dt, const std::vector<BarycentricEvent>& events);
    void append(const float* values, size_t count, bool final, std::vector<float>& output);
    const BarycentricResampleResult& result() const { return result_; }
private:
    float local_mean(size_t center) const;
    size_t samples_, halfwindow_, input_ = 0, cursor_ = 0, base_ = 0, event_ = 0;
    const std::vector<BarycentricEvent>& events_;
    std::deque<float> pending_;
    BarycentricResampleResult result_;
    bool finished_ = false;
};
BarycentricResampleResult resample_barycentric_dat(const std::string& path,
    size_t sample_count, double dt, const std::vector<BarycentricEvent>& events);
