#include "barycentric.h"
#include <gsl/gsl_multifit.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

extern "C" void barycenter(double*, double*, double*, long, char*, char*, char*, char*);

std::array<double, 9> phase_transform(const std::vector<double>& output_mjd,
                                      const std::vector<double>& input_mjd) {
    if (output_mjd.size() != input_mjd.size() || output_mjd.size() < 4)
        throw std::runtime_error("Barycentric phase fit needs at least four paired times");
    const size_t n = output_mjd.size();
    const double scale = (output_mjd.back() - output_mjd.front()) * 86400.0;
    if (!(scale > 0.0) || !std::isfinite(scale))
        throw std::runtime_error("Invalid barycentric time grid");
    gsl_matrix* design = gsl_matrix_alloc(n, 3);
    gsl_matrix* cov = gsl_matrix_alloc(3, 3);
    gsl_vector* phase = gsl_vector_alloc(n);
    gsl_vector* coeff = gsl_vector_alloc(3);
    gsl_multifit_linear_workspace* work = gsl_multifit_linear_alloc(n, 3);
    // Scale time columns for conditioning; coefficients retain Hz, Hz/s, Hz/s^2.
    for (size_t row = 0; row < n; ++row) {
        double x = (output_mjd[row] - output_mjd.front()) * 86400.0 / scale;
        gsl_matrix_set(design, row, 0, x);
        gsl_matrix_set(design, row, 1, 0.5 * x * x);
        gsl_matrix_set(design, row, 2, x * x * x / 6.0);
    }
    std::array<double, 9> matrix{};
    int status = 0;
    for (int col = 0; col < 3; ++col) {
        for (size_t row = 0; row < n; ++row) {
            double t = (input_mjd[row] - input_mjd.front()) * 86400.0;
            gsl_vector_set(phase, row, col == 0 ? t : (col == 1 ? 0.5*t*t : t*t*t/6.0));
        }
        double residual;
        status |= gsl_multifit_linear(design, phase, coeff, cov, &residual, work);
        double divisor = scale;
        for (int row = 0; row < 3; ++row) {
            matrix[row*3+col] = gsl_vector_get(coeff, row) / divisor;
            divisor *= scale;
        }
    }
    gsl_multifit_linear_free(work);
    gsl_vector_free(coeff); gsl_vector_free(phase);
    gsl_matrix_free(cov); gsl_matrix_free(design);
    if (status || !std::all_of(matrix.begin(), matrix.end(), [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("Barycentric phase fit failed");
    return matrix;
}

std::array<double, 3> transform_spin(const std::array<double, 9>& matrix,
                                    double f, double fd, double fdd) {
    std::array<double, 3> result{};
    for (int row = 0; row < 3; ++row)
        result[row] = matrix[row*3]*f + matrix[row*3+1]*fd + matrix[row*3+2]*fdd;
    if (!(result[0] > 0.0) || !std::all_of(result.begin(), result.end(), [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid converted spin parameters");
    return result;
}

BarycentricGrid make_barycentric_grid(const ObsHeader& header, double duration) {
    // Same observatory identifiers and 20-second grid as fold_GPU.py.
    const std::map<std::string, std::string> scopes = {
        {"gbt","GB"},{"arecibo","AO"},{"vla","VL"},{"parkes","PK"},
        {"jodrell","JB"},{"gb43m","G1"},{"gb 140ft","G1"},{"nrao20","G1"},
        {"nancay","NC"},{"effelsberg","EF"},{"srt","SR"},{"fast","FA"},
        {"wsrt","WT"},{"gmrt","GM"},{"chime","CH"},{"lofar","LF"},
        {"lwa","LW"},{"mwa","MW"},{"meerkat","MK"},{"ata","AT"},
        {"k7","K7"},{"geocenter","0 "}};
    std::string telescope = header.telescope;
    std::transform(telescope.begin(), telescope.end(), telescope.begin(), [](unsigned char x) { return std::tolower(x); });
    auto site = scopes.find(telescope);
    if (site == scopes.end()) throw std::runtime_error("--bary: unknown observatory " + header.telescope);
    if (header.ra_str == "Unknown" || header.dec_str == "Unknown" || header.ra_str.empty() || header.dec_str.empty())
        throw std::runtime_error("--bary requires source RA/DEC");
    if (!(duration > 0.0) || !std::isfinite(duration) || !std::isfinite(header.tstart_mjd))
        throw std::runtime_error("--bary requires a valid epoch and positive duration");
    const size_t n = static_cast<size_t>(duration * 1.1 / 20.0 + 6);
    std::vector<double> topo(n), bary(n), velocity(n);
    for (size_t i = 0; i < n; ++i) topo[i] = header.tstart_mjd + i * 20.0 / 86400.0;
    std::string ra = header.ra_str, dec = header.dec_str, obs = site->second, ephem = "DE421";
    // Use the same PRESTO backend as fold_GPU.py. Current PrestoZL uses ERFA,
    // whose built-in ephemeris ignores the compatibility argument "DE421".
    barycenter(topo.data(), bary.data(), velocity.data(), n, ra.data(), dec.data(), obs.data(), ephem.data());
    BarycentricGrid grid;
    grid.observatory = obs;
    grid.topo_mjd = std::move(topo); grid.bary_mjd = std::move(bary); grid.velocity = std::move(velocity);
    grid.avg_voverc = std::accumulate(grid.velocity.begin(), grid.velocity.end(), 0.0) / n;
    return grid;
}

BarycentricContext make_barycentric_context(const ObsHeader& header, double duration) {
    auto grid = make_barycentric_grid(header, duration);
    const auto& topo = grid.topo_mjd;
    const auto& bary = grid.bary_mjd;
    BarycentricContext context;
    context.tepoch = topo.front(); context.bepoch = bary.front();
    context.observatory = grid.observatory;
    context.avgvoverc = grid.avg_voverc;
    context.bary_to_topo = phase_transform(topo, bary);
    context.topo_to_bary = phase_transform(bary, topo);
    return context;
}

std::vector<BarycentricEvent> barycentric_events(const std::vector<double>& topo,
    const std::vector<double>& bary, double dt, size_t samples) {
    if (topo.size() != bary.size() || topo.size() < 2 || !(dt > 0.0))
        throw std::runtime_error("Invalid barycentric sample grid");
    const double offset = bary.front() - topo.front();
    long long previous = 0;
    double old_shift = 0.0, old_sample = 0.0;
    std::vector<BarycentricEvent> events;
    for (size_t i = 1; i < topo.size(); ++i) {
        const double shift = ((bary[i] - topo[i]) - offset) * 86400.0 / dt;
        const double sample = (topo[i] - topo.front()) * 86400.0 / dt;
        if (!std::isfinite(shift) || !(sample > old_sample))
            throw std::runtime_error("Invalid barycentric grid ordering");
        const long long current = static_cast<long long>(std::floor(shift + 0.5));
        const int direction = current >= previous ? 1 : -1;
        for (long long j = 0; j < std::abs(current - previous); ++j) {
            const double target = previous + (j + 0.5) * direction;
            const double crossing = old_sample + (target - old_shift) * (sample - old_sample) / (shift - old_shift);
            // Reject beyond-observation crossings before nearest-even rounding.
            if (crossing >= 0.0 && crossing < samples)
                events.push_back({static_cast<size_t>(std::nearbyint(crossing)), direction});
        }
        previous = current; old_shift = shift; old_sample = sample;
    }
    std::stable_sort(events.begin(), events.end(), [](auto a, auto b) { return a.sample < b.sample; });
    return events;
}

BarycentricStream::BarycentricStream(size_t samples, double dt, const std::vector<BarycentricEvent>& events):
    samples_(samples), halfwindow_(1), events_(events) {
    if (!samples || !(dt > 0.0)) throw std::runtime_error("Invalid barycentric stream size or dt");
    halfwindow_ = std::max<size_t>(1, static_cast<size_t>(std::nearbyint(10.0 / dt)));
    size_t previous = 0;
    for (auto event : events) {
        if (event.sample > samples || event.sample < previous || (event.direction != 1 && event.direction != -1))
            throw std::runtime_error("Invalid barycentric stream event");
        previous = event.sample;
    }
}

float BarycentricStream::local_mean(size_t center) const {
    const size_t first = center > halfwindow_ ? center - halfwindow_ : 0;
    const size_t last = std::min(samples_, center + halfwindow_);
    if (first < base_ || last > input_ || last <= first)
        throw std::runtime_error("Barycentric insertion window is unavailable");
    double sum = 0.0;
    for (size_t j = first; j < last; ++j) sum += pending_[j - base_];
    return static_cast<float>(sum / (last - first));
}

void BarycentricStream::append(const float* values, size_t count, bool final, std::vector<float>& output) {
    if (finished_ || count > samples_ - input_ || (final && input_ + count != samples_))
        throw std::runtime_error("Invalid barycentric streaming input length");
    pending_.insert(pending_.end(), values, values + count);
    input_ += count;
    const size_t safe_end = final ? samples_ : (input_ > halfwindow_ ? input_ - halfwindow_ : 0);
    while (cursor_ < safe_end || (event_ < events_.size() && events_[event_].sample <= cursor_ && cursor_ <= safe_end)) {
        if (event_ < events_.size() && events_[event_].sample <= cursor_) {
            if (events_[event_].direction > 0) {
                output.push_back(local_mean(cursor_));
                ++result_.inserted; ++result_.output_samples;
            } else if (cursor_ < samples_) { ++cursor_; ++result_.deleted; }
            ++event_;
            continue;
        }
        const size_t next = event_ < events_.size() ? events_[event_].sample : samples_;
        const size_t stop = std::min(safe_end, next);
        output.insert(output.end(), pending_.begin() + (cursor_ - base_), pending_.begin() + (stop - base_));
        result_.output_samples += stop - cursor_; cursor_ = stop;
    }
    if (final) {
        if (result_.output_samples % 2) {
            output.push_back(local_mean(samples_));
            ++result_.output_samples; ++result_.alignment_padding;
        }
        finished_ = true;
    }
    const size_t retain_from = cursor_ > halfwindow_ ? cursor_ - halfwindow_ : 0;
    while (base_ < retain_from) { pending_.pop_front(); ++base_; }
}

BarycentricResampleResult resample_barycentric_dat(const std::string& path,
    size_t samples, double dt, const std::vector<BarycentricEvent>& events) {
    if (!samples || !(dt > 0.0) || std::filesystem::file_size(path) != samples * sizeof(float))
        throw std::runtime_error("Barycentric DAT size disagrees with sample count");
    int input = ::open(path.c_str(), O_RDONLY);
    if (input < 0) throw std::runtime_error("Cannot open DAT for barycentering");
    void* mapped = mmap(nullptr, samples * sizeof(float), PROT_READ, MAP_PRIVATE, input, 0);
    ::close(input);
    if (mapped == MAP_FAILED) throw std::runtime_error("Cannot map DAT for barycentering");
    const float* data = static_cast<const float*>(mapped);
    const std::string temporary = path + ".tmp-bary";
    if (std::filesystem::exists(temporary)) {
        munmap(mapped, samples * sizeof(float));
        throw std::runtime_error("Barycentric temporary file already exists");
    }
    BarycentricResampleResult result;
    try {
        std::ofstream output(temporary, std::ios::binary);
        if (!output) throw std::runtime_error("Cannot create barycentric DAT");
        BarycentricStream stream(samples, dt, events);
        for (size_t first = 0; first < samples; first += 16384) {
            const size_t count = std::min<size_t>(16384, samples - first);
            std::vector<float> buffer;
            stream.append(data + first, count, first + count == samples, buffer);
            output.write(reinterpret_cast<const char*>(buffer.data()), buffer.size() * sizeof(float));
        }
        result = stream.result();
        output.close();
        if (!output) throw std::runtime_error("Failed writing barycentric DAT");
        std::filesystem::rename(temporary, path);
    } catch (...) {
        munmap(mapped, samples * sizeof(float));
        std::filesystem::remove(temporary);
        throw;
    }
    munmap(mapped, samples * sizeof(float));
    return result;
}
