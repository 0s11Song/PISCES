
#include "header.h"
#include "dm_utils.h"
#include <iostream>
#include <fstream>
#include <string>
#include <iomanip>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cout << "Usage: calc_dmlist <filename> --dm-min <min> --dm-max <max> [--ddm <step>] [--dm-precision] "
                  << "[--tpulse <s:0.0005>] [--sparseness <s:0.8>] [--piecewise-uniform] "
                  << "[--crafts-dm-grid] [--out <out.txt>]" << std::endl;
        return 1;
    }

    std::string filename = "";
    double dm_min = 0.0, dm_max = 100.0, ddm = -1.0;
    double tpulse = 0.5e-3, sparseness = 0.8;
    bool piecewise_uniform = false;
    bool crafts_grid = false;
    int dm_precision = 2;
    std::string outfile = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dm-min" && i + 1 < argc) {
            dm_min = std::stod(argv[++i]);
        } else if (arg == "--dm-max" && i + 1 < argc) {
            dm_max = std::stod(argv[++i]);
        } else if (arg == "--ddm" && i + 1 < argc) {
            ddm = std::stod(argv[++i]);
        } else if (arg == "--tpulse" && i + 1 < argc) {
            tpulse = std::stod(argv[++i]);
        } else if (arg == "--sparseness" && i + 1 < argc) {
            sparseness = std::stod(argv[++i]);
        } else if (arg == "--piecewise-uniform") {
            piecewise_uniform = true;
        } else if (arg == "--crafts-dm-grid") {
            crafts_grid = true;
        } else if (arg == "--dm-precision") {
            dm_precision = 8;
        } else if (arg == "--out" && i + 1 < argc) {
            outfile = argv[++i];
        } else if (!arg.empty() && arg[0] != '-') {
            filename = arg;
        }
    }

    std::vector<double> dmlist;

    if (ddm > 0.0) {
        dmlist = build_fixed_dm_list(dm_min, dm_max, ddm);
    } else {
        if (filename.empty()) {
            std::cerr << "Error: filename is required for adaptive DM list generation." << std::endl;
            return 1;
        }
        ObsHeader hdr;
        if (!read_header(filename, hdr)) {
            std::cerr << "Error: failed to read header from " << filename << std::endl;
            return 1;
        }
        hdr.print();
        dmlist = build_adaptive_dm_list(dm_min, dm_max, hdr.tsamp, hdr.fmin, hdr.fmax, hdr.df,
                                        tpulse, sparseness, piecewise_uniform, crafts_grid);
    }

    std::cout << "Generated " << dmlist.size() << " DM trials from "
              << format_dm_label(dmlist.front(), dm_precision)
              << " to " << format_dm_label(dmlist.back(), dm_precision) << " cm^-3 pc." << std::endl;

    if (!outfile.empty()) {
        std::ofstream out(outfile);
        if (!out.is_open()) {
            std::cerr << "Error: Cannot open " << outfile << " for writing." << std::endl;
            return 1;
        }
        for (double dm : dmlist) {
            out << std::setprecision(17) << dm << '\n';
        }
        std::cout << "Saved DM list to " << outfile << std::endl;
    } else {
        std::cout << "First 10 DM values: ";
        for (size_t i = 0; i < std::min((size_t)10, dmlist.size()); ++i) {
            std::cout << format_dm_label(dmlist[i], dm_precision) << " ";
        }
        std::cout << std::endl;
    }

    return 0;
}
