#include "gaffa/warp_ffa_searcher.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.f32> <nsamples> <tsamp> <a_min> <a_max> <da> <snr_threshold> <device>\n"
              << "  input.f32: binary float32 file\n"
              << "  nsamples: number of float samples\n"
              << "  tsamp: sampling interval in seconds\n"
              << "  a_min, a_max, da: acceleration search grid (m/s^2)\n"
              << "  snr_threshold: detection threshold (e.g. 6.0)\n"
              << "  device: GPU device ID (e.g. 0)\n";
}

int main(int argc, char** argv) {
    try {
        if (argc < 9) {
            print_usage(argv[0]);
            return 2;
        }

        const std::string path = argv[1];
        const std::size_t nsamples = std::stoull(argv[2]);
        const double tsamp = std::stod(argv[3]);
        const double a_min = std::stod(argv[4]);
        const double a_max = std::stod(argv[5]);
        const double da = std::stod(argv[6]);
        const float snr_threshold = std::stof(argv[7]);
        const int device = std::stoi(argv[8]);

        std::cout << "Reading input time series: " << path << " (" << nsamples << " samples)\n";
        std::vector<float> data(nsamples);
        std::ifstream input_file(path, std::ios::binary);
        if (!input_file) {
            std::cerr << "Error: cannot open " << path << std::endl;
            return 1;
        }
        input_file.read(reinterpret_cast<char*>(data.data()), nsamples * sizeof(float));
        if (input_file.gcount() != static_cast<std::streamsize>(nsamples * sizeof(float))) {
            std::cerr << "Error: file size does not match nsamples\n";
            return 1;
        }

        gaffa::WarpFfaSearcherOptions opts{
            .device_id = device,
            .nsamples = nsamples,
            .tsamp = tsamp,
            .period_min = 0.1,
            .period_max = 10.0,
            .bins_min = 256,
            .bins_max = 1024,
            .min_periods = 2,
            .duty_cycle_max = 0.20,
            .width_trial_spacing = 1.5,
            .series_tile_size = 1,
            .enable_gpu_preprocess = false,
        };

        std::cout << "Initializing GPU WarpFfaSearcher on device " << device << "...\n";
        gaffa::WarpFfaSearcher searcher(opts);

        searcher.load_dm_batch(data.data(), 1, false);

        std::vector<double> accels;
        for (double a = a_min; a <= a_max + 1e-9; a += da) {
            accels.push_back(a);
        }
        std::cout << "Searching " << accels.size() << " accelerations in range ["
                  << a_min << ", " << a_max << "] with da=" << da << "...\n";

        auto t0 = std::chrono::steady_clock::now();
        std::size_t total_peaks = 0;

        for (double accel : accels) {
            auto peaks = searcher.search_acceleration(accel, snr_threshold);
            total_peaks += peaks.size();
            for (const auto& p : peaks) {
                if (p.snr >= 8.0f) {
                    std::cout << "CAND: accel=" << std::fixed << std::setprecision(2) << p.accel
                              << " P0=" << std::setprecision(7) << p.period
                              << " f0=" << std::setprecision(5) << p.frequency
                              << " width=" << p.width
                              << " SNR=" << std::setprecision(2) << p.snr
                              << "\n";
                }
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "Search complete in " << elapsed << " s ("
                  << (elapsed / accels.size()) << " s/accel). Total raw peaks: "
                  << total_peaks << std::endl;

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
