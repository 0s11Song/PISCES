#include "common.h"
#include "header.h"
#include "dm_utils.h"
#include "presto_inf.h"
#include "raw_io.h"
#include "cuda_common.cuh"
#include "fold_kernel.cuh"
#include "iqrm_gpu.cuh"
#include "rfi_preprocess.h"
#include "native_rfi_cache.h"
#include "barycentric.h"
#include "fold_clfd.h"
#include "prepfold_pool.h"
#include "prepfold_path.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <chrono>
#include <sstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <filesystem>
#include <limits>
#include <spawn.h>
#include <cerrno>
#include <memory>
#include <tuple>
#include <algorithm>
#include <numeric>
extern char **environ;


std::string json_string(const std::string& value) {
    std::ostringstream out; out << '"';
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') out << '\\' << ch;
        else if (ch < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << (int)ch << std::dec;
        else out << ch;
    }
    out << '"'; return out.str();
}

struct Candidate {
    int id = 0;
    double dm = 0.0;
    double period = 0.0;  // seconds
    double f0 = 0.0;      // Hz
    double fdot = 0.0;    // Hz/s
    double fdotdot = 0.0; // Hz/s^2
    bool fixed_fold = false;
};


struct DerivedFold {
    int nbin;
    double* d_weight_sq = nullptr;
    std::vector<double> part_weight_sq{};
};

struct FoldGroup {
    int first = 0, count = 0, nsub = 0, nbin = 0, npart = 0;
    std::vector<DerivedFold> derived;
    double *d_prof = nullptr, *d_buffer = nullptr, *d_weight_sq = nullptr;
    double *d_startphs = nullptr, *d_phaseadded = nullptr, *d_stats = nullptr;
    size_t prof_total_bytes = 0, stats_total_bytes = 0, phs_nbytes = 0;
    std::vector<double> part_exposure, part_weight_sq;
    std::vector<double> part_profiles, part_stats, time_edges{0.0};
    int current_part = 0;
    std::string edges_file;
};

std::tuple<int, int, int> period_fold_layout(double period, int nchans, int nsub, int nbin, int npart,
                                            double duration, size_t total_gulps) {
    int band = period < .03 ? 0 : (period < .4 ? 1 : 2);
    const int subbands[] = {32, 64, 128};
    const int bins[] = {32, 64, 512};
    const int parts[] = {64, 32, 16};
    if (nsub == 0) {
        nsub = std::min(nchans, subbands[band]);
        while (nchans % nsub != 0) --nsub;
    }
    int resolved_nbin = nbin ? nbin : bins[band];
    int resolved_npart = npart;
    if (resolved_npart == 0)
        resolved_npart = static_cast<int>(std::min<double>(parts[band], std::max(1.0, std::floor(duration / period))));
    return {nsub, resolved_nbin, static_cast<int>(std::min<size_t>(resolved_npart, total_gulps))};
}

void normalize_fold_profile(double* profile, double* stats, const double* exposure,
                            const double* weight_sq, int nbin) {
    const double target = stats[0] / nbin;
    const double scale = stats[2] * target * target;
    double mean = 0.0, variance = 0.0;
    int exposed = 0;
    for (int bin = 0; bin < nbin; ++bin) {
        const double e = exposure[bin];
        profile[bin] = e > 0.0 ? profile[bin] * target / e : stats[1] * target;
        mean += profile[bin] / nbin;
        if (e > 0.0) {
            variance += scale * weight_sq[bin] / (e * e);
            ++exposed;
        }
    }
    double chi = 0.0;
    for (int bin = 0; bin < nbin; ++bin) {
        const double e = exposure[bin];
        const double v = e > 0.0 ? scale * weight_sq[bin] / (e * e) : 0.0;
        const double diff = profile[bin] - mean;
        if (v > 1e-20) chi += diff * diff / v;
    }
    // PFD stores one variance per profile. Use each exposed bin's variance
    // for its contribution to the row's chi-square.
    stats[3] = nbin;
    stats[4] = mean;
    stats[5] = exposed ? variance / exposed : 0.0;
    stats[6] = exposed > 1 ? chi / (exposed - 1) : 0.0;
}

struct FoldProduct {
    std::vector<double> profiles, stats;
};

FoldProduct make_fold_product(const FoldGroup& group, int candidate, int nbin,
                              const std::vector<double>& part_weight_sq,
                              const FoldProduct* primary = nullptr) {
    const int factor = group.nbin / nbin;
    const size_t rows = (size_t)group.npart * group.nsub;
    FoldProduct product{std::vector<double>(rows * nbin), std::vector<double>(rows * 8)};
    std::vector<double> exposure(nbin);
    for (int part = 0; part < group.npart; ++part) {
        const size_t row = (size_t)part * group.nsub;
        if (primary && primary->stats[row * 8] == 0.0) {
            // Retain the primary CLFD mask and the derived row's bin count.
            for (int sub = 0; sub < group.nsub; ++sub)
                product.stats[(row + sub) * 8 + 3] = nbin;
            continue;
        }
        const size_t trial = (size_t)part * group.count + candidate;
        const size_t input_row = trial * group.nsub;
        const double* fine_exposure = group.part_exposure.data() + trial * group.nbin;
        const double* weight_sq = part_weight_sq.data() + trial * nbin;
        for (int bin = 0; bin < nbin; ++bin) {
            const double* fine = fine_exposure + bin * factor;
            exposure[bin] = std::accumulate(fine, fine + factor, 0.0);
        }
        for (int sub = 0; sub < group.nsub; ++sub) {
            const double* raw = group.part_profiles.data() + (input_row + sub) * group.nbin;
            double* profile = product.profiles.data() + (row + sub) * nbin;
            double* stats = product.stats.data() + (row + sub) * 8;
            std::copy_n(group.part_stats.data() + (input_row + sub) * 8, 8, stats);
            for (int bin = 0; bin < nbin; ++bin) {
                const double* fine = raw + bin * factor;
                profile[bin] = std::accumulate(fine, fine + factor, 0.0);
            }
            normalize_fold_profile(profile, stats, exposure.data(), weight_sq, nbin);
        }
    }
    return product;
}

void write_fold_product(const FoldProduct& product, const std::string& profile_path,
                        const std::string& stats_path) {
    std::ofstream profiles(profile_path, std::ios::binary), stats(stats_path, std::ios::binary);
    profiles.write(reinterpret_cast<const char*>(product.profiles.data()), product.profiles.size() * sizeof(double));
    for (size_t row = 0; row < product.stats.size(); row += 8)
        stats.write(reinterpret_cast<const char*>(product.stats.data() + row), 7 * sizeof(double));
    profiles.close();
    stats.close();
    if (!profiles || !stats) throw std::runtime_error("Failed writing profile/stats payload");
}

void finish_fold_subint(FoldGroup& group, cudaStream_t stream, double end_seconds) {
    const size_t part = group.current_part;
    const size_t coverage = (size_t)group.count * group.nbin;
    const size_t coverage_bytes = coverage * sizeof(double);
    CUDA_CHECK(cudaMemcpyAsync(group.part_profiles.data() + part * (group.prof_total_bytes / sizeof(double)),
                               group.d_prof, group.prof_total_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(group.part_stats.data() + part * (group.stats_total_bytes / sizeof(double)),
                               group.d_stats, group.stats_total_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(group.part_exposure.data() + part * coverage, group.d_buffer, coverage_bytes,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(group.part_weight_sq.data() + part * coverage, group.d_weight_sq, coverage_bytes,
                               cudaMemcpyDeviceToHost, stream));
    for (auto& derived : group.derived) {
        const size_t count = (size_t)group.count * derived.nbin;
        CUDA_CHECK(cudaMemcpyAsync(derived.part_weight_sq.data() + part * count, derived.d_weight_sq,
                                   count * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemsetAsync(derived.d_weight_sq, 0, count * sizeof(double), stream));
    }
    group.time_edges.push_back(end_seconds);
    group.current_part++;
    CUDA_CHECK(cudaMemsetAsync(group.d_prof, 0, group.prof_total_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(group.d_stats, 0, group.stats_total_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(group.d_buffer, 0, coverage_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(group.d_weight_sq, 0, coverage_bytes, stream));
}

std::vector<std::string> split_comma(const std::string& s) {
    std::vector<std::string> tokens;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) tokens.push_back(item);
    }
    return tokens;
}

void print_usage() {
    std::cout << "Usage: pulsar_fold <filename> [options]\n"
              << "Candidate Specification (at least one method):\n"
              << "  --dm <dms>             Comma-separated DM list (e.g. 50.5,100.2)\n"
              << "  --p <periods>          Comma-separated periods in seconds (e.g. 0.5,1.2)\n"
              << "  --f <freqs>            Comma-separated frequencies in Hz (e.g. 2.0,0.833)\n"
              << "  --fd <fd_list>         Comma-separated fdot in Hz/s\n"
              << "  --fdd <fdd_list>       Comma-separated fdotdot in Hz/s^2\n"
              << "  --cands <file>         Text file with columns: DM Period [fdot fdotdot]\n"
              << "Folding Parameters:\n"
              << "  --nsub <nsub>          Subbands; omitted: select by period\n"
              << "  --nbin <nbin>          Profile bins; omitted: select by period\n"
              << "  --npart <npart>        Subintegrations; omitted: select by period/duration\n"
              << "  --gulp <samples>       Fold gulp size (default: 32768)\n"
              << "  --T <start:end>       Fractional observation window (default: 0:1)\n"
              << "  --mem-cache-in <path> Read native-width data and saved RFI results\n"
              << "  --num-gulps <N>        Limit number of gulps to process (default: all)\n"
              << "  --cand-batch-size <N>  Max candidates per GPU batch (default: 256)\n"
              << "  --sumNsamp <N>         Downsampling factor (default: 1)\n"
              << "  --runavg / --no-runavg  Gulp mean subtraction (default: on)\n"
              << "  --nosearch             Fix all candidates at their input spin parameters\n"
              << "  --crafts-short-review  Use a local period and DM fit in short CRAFTS plots\n"
              << "  --clfd <q>             Time CLFD IQR multiplier (default: 2; <=0 off)\n"
              << "  --clfd-upper           Reject only the high-AD tail of time CLFD\n"
              << "  --bary                 Compute barycentric spin parameters and PFD metadata\n"
              << "  --cand-frame <frame>   Input spin frame: bary (with --bary) or topo (otherwise)\n"
              << "  --refdm DM             Override header reference DM for plot coordinates only\n"
              << "  --invDM                Reverse dispersion; PFD records residual DM=0 after full alignment\n"
              << "  --zerodm               Enable GULP-compatible mean Zero-DM\n"
              << "  --iqrm                 Enable channel IQRM before Zero-DM\n"
              << "  --iqrm-edge            Supplement IQRM at the band edges (experimental)\n"
              << "  --iqrm-sigma <sigma>   Positive IQRM threshold (default: 3)\n"
              << "  --iqrm-radius <frac>   IQRM channel fraction (0 < frac < 1)\n"
              << "  --rad <N>              Exact IQRM radius in channels (1..nchan-1); overrides --iqrm-radius\n"
              << "  --zap <file>           Channel zap list file\n"
              << "  --device <id>          CUDA GPU device ID (default: 0)\n"
              << "  --outdir <dir>         Output directory (default: current directory)\n"
              << "  --basename <name>      Override basename for candidate output files\n"
              << "  --pool-size <N>        Maximum concurrent prepfoldzz processes (default: 1)\n"
              << "  --prepfold             Run prepfoldzz to generate .pfd and .png plots\n"
              << "  --ps-only              Generate PFD and PostScript diagnostics for deferred PNG rendering\n"
              << "  --defer-plot           Generate PFD now and record inputs for later diagnostics\n"
              << "  --nonnegative-dm-plot  Clip the local DM curve at zero, using residual DM for --invDM\n"
              << "  --search-dm-plot      Label the fold and DM curve in search coordinates\n"
              << "  --screening-stats      Include DM response statistics in .bestprof\n"
              << "  --dm-precision         Enable 8-decimal high DM precision mode in candidate labels (default: 2 decimals)\n"
              << "  -h, --help             Show this help message\n";
}

int run_main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string filename = "";
    std::string dm_str = "", p_str = "", f_str = "", fd_str = "", fdd_str = "";
    std::string cands_file = "";
    std::string zap_file = "";
    std::string outdir = ".";
    std::string mem_cache_in;
    std::string basename_override = "";
    int nsubbands = 0;
    int numprof = 0;
    int npart = 0;
    size_t gulp_size = 32768;
    size_t num_gulps = 0;
    int cand_batch_size = 256;
    int pool_size = 1;
    int sumNsamp = 1;
    std::string time_window = "0:1";
    bool fold_runavg = true;
    double clfd_q = 2.0;
    bool clfd_upper = false;
    bool force_nosearch = false;
    bool crafts_short_review = false;
    bool use_invDM = false;
    double refdm_override = 0.0;
    bool have_refdm_override = false;
    bool use_bary = false;
    std::string candidate_frame;
    bool zerodm = false;
    bool use_iqrm = false, iqrm_edge = false;
    int iqrm_rad_channels = 0;
    float iqrm_sigma = 3.f, iqrm_radius = .10f;
    bool run_prepfold = true;
    bool run_plot = false;
    bool ps_only = false;
    bool defer_plot = false;
    bool nonnegative_dm_plot = false;
    bool search_dm_plot = false;
    bool screening_stats = false;
    int dm_precision = 2;
    int device_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--dm" && i + 1 < argc) {
            dm_str = argv[++i];
        } else if (arg == "--p" && i + 1 < argc) {
            p_str = argv[++i];
        } else if (arg == "--f" && i + 1 < argc) {
            f_str = argv[++i];
        } else if (arg == "--fd" && i + 1 < argc) {
            fd_str = argv[++i];
        } else if (arg == "--fdd" && i + 1 < argc) {
            fdd_str = argv[++i];
        } else if (arg == "--cands" && i + 1 < argc) {
            cands_file = argv[++i];
        } else if (arg == "--nsub" && i + 1 < argc) {
            nsubbands = std::stoi(argv[++i]);
            if (nsubbands <= 0) throw std::runtime_error("Fold dimensions must be positive");
        } else if (arg == "--nbin" && i + 1 < argc) {
            numprof = std::stoi(argv[++i]);
            if (numprof <= 0) throw std::runtime_error("Fold dimensions must be positive");
        } else if (arg == "--npart" && i + 1 < argc) {
            npart = std::stoi(argv[++i]);
            if (npart <= 0) throw std::runtime_error("Fold dimensions must be positive");
        } else if (arg == "--gulp" && i + 1 < argc) {
            gulp_size = std::stoul(argv[++i]);
        } else if (arg == "--num-gulps" && i + 1 < argc) {
            num_gulps = std::stoul(argv[++i]);
        } else if (arg == "--cand-batch-size" && i + 1 < argc) {
            cand_batch_size = std::stoi(argv[++i]);
        } else if (arg == "--pool-size" && i + 1 < argc) {
            size_t consumed = 0;
            std::string value = argv[++i];
            pool_size = std::stoi(value, &consumed);
            if (consumed != value.size() || pool_size <= 0)
                throw std::runtime_error("--pool-size must be a positive integer");
        } else if (arg == "--T" && i + 1 < argc) {
            time_window = argv[++i];
        } else if (arg == "--mem-cache-in" && i + 1 < argc) {
            mem_cache_in = argv[++i];
        } else if (arg == "--sumNsamp" && i + 1 < argc) {
            sumNsamp = std::stoi(argv[++i]);
        } else if (arg == "--runavg") {
            fold_runavg = true;
        } else if (arg == "--nosearch") {
            force_nosearch = true;
        } else if (arg == "--crafts-short-review") {
            crafts_short_review = true;
        } else if (arg == "--no-runavg") {
            fold_runavg = false;
        } else if (arg == "--clfd" && i + 1 < argc) {
            clfd_q = std::stod(argv[++i]);
        } else if (arg == "--clfd-upper") {
            clfd_upper = true;
        } else if (arg == "--bary") {
            use_bary = true;
        } else if (arg == "--cand-frame" && i + 1 < argc) {
            candidate_frame = argv[++i];
        } else if (arg == "--refdm" && i + 1 < argc) {
            refdm_override = std::stod(argv[++i]);
            if (!std::isfinite(refdm_override)) throw std::runtime_error("Invalid --refdm");
            have_refdm_override = true;
        } else if (arg == "--invDM") {
            use_invDM = true;
        } else if (arg == "--zerodm") {
            zerodm = true;
        } else if (arg == "--iqrm") {
            use_iqrm = true;
        } else if (arg == "--iqrm-edge") {
            iqrm_edge = true;
        } else if (arg == "--iqrm-sigma" && i + 1 < argc) {
            iqrm_sigma = std::stof(argv[++i]);
        } else if (arg == "--rad" && i + 1 < argc) {
            std::string value = argv[++i];
            size_t consumed = 0;
            iqrm_rad_channels = std::stoi(value, &consumed);
            if (consumed != value.size() || iqrm_rad_channels <= 0)
                throw std::runtime_error("--rad must be a positive integer channel count");
        } else if (arg == "--iqrm-radius" && i + 1 < argc) {
            iqrm_radius = std::stof(argv[++i]);
        } else if (arg == "--zap" && i + 1 < argc) {
            zap_file = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            device_id = std::stoi(argv[++i]);
        } else if (arg == "--outdir" && i + 1 < argc) {
            outdir = argv[++i];
        } else if (arg == "--basename" && i + 1 < argc) {
            basename_override = argv[++i];
        } else if (arg == "--plot") {
            run_plot = true;
        } else if (arg == "--ps-only") {
            run_plot = true;
            ps_only = true;
        } else if (arg == "--defer-plot") {
            run_plot = true;
            defer_plot = true;
        } else if (arg == "--nonnegative-dm-plot") {
            nonnegative_dm_plot = true;
        } else if (arg == "--search-dm-plot") {
            search_dm_plot = true;
        } else if (arg == "--screening-stats") {
            screening_stats = true;
        } else if (arg == "--prepfold") {
            run_prepfold = true;
        } else if (arg == "--no-prepfold") {
            run_prepfold = false;
        } else if (arg == "--dm-precision") {
            dm_precision = 8;
        } else if (!arg.empty() && arg[0] != '-') {
            if (!filename.empty()) throw std::runtime_error("Only one input file may be specified");
            filename = arg;
        } else {
            throw std::runtime_error("Unknown or incomplete option: " + arg);
        }
    }

    if (filename.empty()) {
        std::cerr << "Error: Input file must be specified.\n";
        return 1;
    }

    if (defer_plot && (!run_prepfold || ps_only))
        throw std::runtime_error("--defer-plot requires prepfold and cannot be combined with --ps-only");
    if (!std::isfinite(clfd_q)) throw std::runtime_error("--clfd must be finite");
    if (gulp_size == 0 || sumNsamp <= 0 || gulp_size % sumNsamp != 0 ||
        gulp_size > (size_t)std::numeric_limits<int>::max() || nsubbands < 0 ||
        numprof < 0 || numprof == 1 || numprof > 2048 || npart < 0 || cand_batch_size <= 0 || device_id < 0 ||
        (iqrm_edge && !use_iqrm) || !std::isfinite(iqrm_sigma) || iqrm_sigma <= 0 ||
        !std::isfinite(iqrm_radius) || iqrm_radius <= 0 || iqrm_radius >= 1)
        throw std::runtime_error("Invalid folding dimensions, gulp, downsampling or IQRM configuration");
    if (candidate_frame.empty()) candidate_frame = use_bary ? "bary" : "topo";
    if ((candidate_frame != "topo" && candidate_frame != "bary") ||
        (candidate_frame == "bary" && !use_bary))
        throw std::runtime_error("--cand-frame must be topo or bary; bary requires --bary");
    // Resolve once before expensive GPU work; never follow /proc/self/exe during export.
    const std::filesystem::path prepfold_executable = run_prepfold
        ? resolve_prepfold_executable() : std::filesystem::path();
    outdir = std::filesystem::absolute(outdir).string();
    std::filesystem::create_directories(outdir);
    if (std::filesystem::exists(std::filesystem::path(outdir) / "folding_manifest.json"))
        throw std::runtime_error("Fold manifest already exists; use a fresh outdir");
    // 1. Parse candidates
    std::vector<Candidate> cands;

    if (!cands_file.empty()) {
        std::ifstream cin(cands_file);
        if (!cin) throw std::runtime_error("Cannot open candidates file");
        std::string line;
        int cid = 0;
        while (std::getline(cin, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos || line[line.find_first_not_of(" \t")] == '#') continue;
            std::stringstream ss(line);
            Candidate c;
            c.id = cid++;
            c.fixed_fold = line.find("Type=FFA") != std::string::npos;
            if (!(ss >> c.dm >> c.period)) throw std::runtime_error("Invalid candidate DM/period row");
            if (ss >> c.fdot) {
                ss >> c.fdotdot;
            }
            if (!(c.period > 0.0)) throw std::runtime_error("Candidate period must be positive");
            if (c.period > 0.0) {
                c.f0 = 1.0 / c.period;
                cands.push_back(c);
            }
        }
        std::cout << "Loaded " << cands.size() << " candidates from " << cands_file << std::endl;
    } else if (!dm_str.empty() && (!p_str.empty() || !f_str.empty())) {
        auto dms = split_comma(dm_str);
        auto periods = !p_str.empty() ? split_comma(p_str) : std::vector<std::string>();
        auto freqs = !f_str.empty() ? split_comma(f_str) : std::vector<std::string>();
        auto fdots = split_comma(fd_str);
        auto fddots = split_comma(fdd_str);

        size_t n = dms.size();
        for (size_t i = 0; i < n; ++i) {
            Candidate c;
            c.id = static_cast<int>(i);
            c.dm = std::stod(dms[i]);
            if (!periods.empty() && i < periods.size()) {
                c.period = std::stod(periods[i]);
                c.f0 = 1.0 / c.period;
            } else if (!freqs.empty() && i < freqs.size()) {
                c.f0 = std::stod(freqs[i]);
                c.period = 1.0 / c.f0;
            }
            if (i < fdots.size()) c.fdot = std::stod(fdots[i]);
            if (i < fddots.size()) c.fdotdot = std::stod(fddots[i]);
            cands.push_back(c);
        }
    }

    if (cands.empty()) {
        std::cerr << "Error: No candidates specified! Use --dm and --p or --cands.\n";
        return 1;
    }

    for (const auto& c : cands)
        if (!std::isfinite(c.dm) || c.dm < 0 || c.dm > std::numeric_limits<float>::max() ||
            !std::isfinite(c.period) || c.period <= 0 || !std::isfinite(c.fdot) || !std::isfinite(c.fdotdot))
            throw std::runtime_error("Candidate parameters must be finite and physically valid");
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    std::cout << "Using CUDA Device [" << device_id << "]: " << prop.name
              << " (" << (prop.totalGlobalMem / (1024 * 1024)) << " MB VRAM)\n";

    ObsHeader header;
    if (!read_header(filename, header)) {
        std::cerr << "Error reading header from " << filename << std::endl;
        return 1;
    }
    if (!basename_override.empty()) {
        header.basename = basename_override;
    } else {
        header.basename = std::filesystem::path(filename).filename().string();
    }
    if (have_refdm_override) header.refdm = refdm_override;
    select_time_window(header, time_window);
    header.print();

    size_t fold_samples = header.nsamples - header.nsamples % sumNsamp;
    if (fold_samples == 0) throw std::runtime_error("Observation has no complete downsampled samples");
    size_t total_gulps = (fold_samples - 1) / gulp_size + 1;
    if (num_gulps > 0 && num_gulps < total_gulps) {
        total_gulps = num_gulps;
        fold_samples = total_gulps * gulp_size;
    }
    const double end_time = fold_samples * header.tsamp;
    const bool short_window = crafts_short_review && end_time <= 13.0 &&
                              !use_bary && !use_invDM && header.refdm == 0.0;
    std::vector<std::tuple<int, int, int>> layouts;
    layouts.reserve(cands.size());
    for (const auto& c : cands)
        layouts.push_back(period_fold_layout(c.period, header.nchans, nsubbands, numprof, npart,
                                              end_time, total_gulps));
    std::stable_sort(cands.begin(), cands.end(), [&](const Candidate& a, const Candidate& b) {
        return layouts[a.id] < layouts[b.id];
    });
    std::vector<FoldGroup> groups;
    for (size_t k = 0; k < cands.size(); ++k) {
        auto [sub, bins, parts] = layouts[cands[k].id];
        if (sub > header.nchans || header.nchans % sub != 0)
            throw std::runtime_error("nsub must divide nchans and cannot exceed nchans");
        if (groups.empty() || std::tie(groups.back().nsub, groups.back().nbin, groups.back().npart) != std::make_tuple(sub, bins, parts)) {
            FoldGroup group;
            group.first = static_cast<int>(k);
            group.nsub = sub; group.nbin = bins; group.npart = parts;
            if (numprof == 0 && bins == 512) group.derived = {{256}, {128}};
            groups.push_back(std::move(group));
        }
        groups.back().count++;
    }
    const std::vector<Candidate> input_cands = cands;
    std::vector<Candidate> bary_cands = cands;
    BarycentricContext bary_context;
    if (use_bary) {
        bary_context = make_barycentric_context(header, end_time);
        for (size_t i = 0; i < cands.size(); ++i) {
            auto& target = candidate_frame == "bary" ? cands[i] : bary_cands[i];
            const auto& source = input_cands[i];
            const auto& matrix = candidate_frame == "bary" ? bary_context.bary_to_topo : bary_context.topo_to_bary;
            auto spin = transform_spin(matrix, source.f0, source.fdot, source.fdotdot);
            target.f0 = spin[0]; target.fdot = spin[1]; target.fdotdot = spin[2];
            target.period = 1.0 / target.f0;
        }
        std::cout << "Barycentric metadata: input=" << candidate_frame
                  << "; GPU fold=topo; observatory=" << bary_context.observatory
                  << "; bary epoch=" << std::setprecision(16) << bary_context.bepoch << "\n";
    }

    IqrmConfig iqrm_cfg;
    iqrm_cfg.radius_frac = iqrm_radius;
    iqrm_cfg.radius_channels = iqrm_rad_channels;
    iqrm_cfg.nsigma = iqrm_sigma;
    iqrm_cfg.edge_supplement = iqrm_edge;
    const int effective_iqrm_radius = iqrm_radius_channels(header.nchans, iqrm_cfg);
    if (use_iqrm) std::cout << "IQRM effective radius: " << effective_iqrm_radius
        << " channels (" << (iqrm_rad_channels ? "explicit --rad" : "radius fraction") << ")\n";
    if (iqrm_edge) std::cout << "IQRM experimental band-edge supplement enabled\n";


    int reverse_band = header.descending ? 1 : 0;
    std::cout << "Frequency Axis: " << (header.ascending ? "Ascending" : "Descending")
              << " | reverse_band=" << reverse_band << std::endl;

    // 2. Compute subband max delay
    double max_cand_dm = 0.0;
    for (const auto& c : cands) {
        if (c.dm > max_cand_dm) max_cand_dm = c.dm;
    }

    std::vector<float> delay_table;
    if (use_invDM)
        compute_inverse_dm_delay_table(header.fchannel, header.tsamp, header.fmin, delay_table);
    else
        compute_dm_delay_table(header.fchannel, header.tsamp, header.fmax, delay_table);
    // Inverse folds align every channel to fmin, including inter-subband delays.
    // PFD profiles are then fully dedispersed and must use residual DM=0.
    size_t max_subband_delay = 0;
    for (const auto& group : groups) {
        int channels_per_sub = header.nchans / group.nsub;
        for (int sub = 0; sub < group.nsub; ++sub) {
            int ref = reverse_band ? sub * channels_per_sub : (sub + 1) * channels_per_sub - 1;
            for (int ch = sub * channels_per_sub; ch < (sub + 1) * channels_per_sub; ++ch) {
                float factor = use_invDM ? delay_table[ch] : delay_table[ch] - delay_table[ref];
                float delay = (float)max_cand_dm * factor;
                if (!std::isfinite(delay) || delay < 0 || delay >= std::numeric_limits<int>::max() - 2.)
                    throw std::runtime_error("Subband delay exceeds supported sample range");
                max_subband_delay = std::max(max_subband_delay, (size_t)std::ceil(delay) + 1);
            }
        }
    }
    std::cout << "Fold lookahead: " << max_subband_delay << " samples; inverse=" << use_invDM << std::endl;

    // 3. Initialize RawReader
    RawReader reader(header, gulp_size, max_subband_delay);
    if (mem_cache_in.empty() && !reader.open()) {
        std::cerr << "Error opening data reader for " << filename << std::endl;
        return 1;
    }

    int max_nsub = 1;
    for (const auto& group : groups) {
        max_nsub = std::max(max_nsub, group.nsub);
        std::cout << "Fold group: cands=" << group.count << " nsub=" << group.nsub
                  << " nbin=" << group.nbin << " npart=" << group.npart << '\n';
    }
    for (const auto& c : cands) {
        auto freq_at = [&](double t) { return c.f0 + c.fdot * t + .5 * c.fdotdot * t * t; };
        double minfreq = std::min(freq_at(0), freq_at(end_time));
        if (c.fdotdot != 0) {
            double turning = -c.fdot / c.fdotdot;
            if (turning > 0 && turning < end_time) minfreq = std::min(minfreq, freq_at(turning));
        }
        if (!std::isfinite(minfreq) || minfreq <= 0) throw std::runtime_error("Nonpositive fold frequency within observation");
    }
    size_t padded_samples = reader.get_max_padded_samples();
    if (padded_samples > (size_t)std::numeric_limits<int>::max())
        throw std::runtime_error("Padded gulp exceeds kernel index range");
    int outgulp = static_cast<int>(gulp_size / sumNsamp);
    double dt_val = header.tsamp * sumNsamp;

    std::cout << "Folding Plan: " << total_gulps << " gulps | cands=" << cands.size()
              << " | layout_groups=" << groups.size()
              << " | batch_size=" << cand_batch_size << std::endl;

    // 4. Load zap channels
    std::vector<int> h_zap_mask = load_rfi_zap(zap_file, header.nchans);
    int valid_chan_count = 0;
    double lowest_channel = header.fmax, highest_channel = header.fmin;
    for (int ch = 0; ch < header.nchans; ++ch) {
        if (h_zap_mask[ch]) continue;
        ++valid_chan_count;
        lowest_channel = std::min(lowest_channel, header.fchannel[ch]);
        highest_channel = std::max(highest_channel, header.fchannel[ch]);
    }
    if (valid_chan_count == 0) throw std::runtime_error("All channels are zapped");

    /* The observation coordinates remain those of the original header.
       Match the logical EOF of the old fold reader, including a final
       partial gulp containing too few samples for a downsampled bin. */
    const bool preprocess = use_iqrm || zerodm || !zap_file.empty();
    std::unique_ptr<NativeRfiCacheReader> memory_cache;
    std::unique_ptr<CachedRfiGulpReader> cached_reader;
    if (!mem_cache_in.empty()) {
        ObsHeader cache_header = header;
        if (preprocess)
            cache_header.nsamples = std::min(header.nsamples, total_gulps * gulp_size);
        memory_cache = std::make_unique<NativeRfiCacheReader>(
            mem_cache_in, header, gulp_size, cache_header.nsamples,
            preprocess, zerodm, h_zap_mask, iqrm_cfg, use_iqrm);
        cached_reader = std::make_unique<CachedRfiGulpReader>(
            cache_header, gulp_size, padded_samples, *memory_cache, preprocess, zerodm);
        std::cout << "Native RFI cache: restoring saved preprocessing from "
                  << mem_cache_in << '\n';
    }

    // 5. Allocate GPU memory
    cudaStream_t stream;
    // RFI prefetch uses the default stream and has its own GPU workspace.
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    float *d_delay_table = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_delay_table, header.nchans * sizeof(float), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_delay_table, delay_table.data(), header.nchans * sizeof(float), cudaMemcpyHostToDevice, stream));



    size_t raw_bytes = padded_samples * header.nchans * sizeof(float);

    float* d_stokes_i = nullptr;
    if (!cached_reader)
        CUDA_CHECK(cudaMallocAsync(&d_stokes_i, padded_samples * header.nchans * sizeof(float), stream));

    float* d_transposed = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_transposed, (size_t)header.nchans * padded_samples * sizeof(float), stream));

    // Allocate Candidate Batch Buffers
    int total_cands = static_cast<int>(cands.size());
    int batch_size = std::min(total_cands, cand_batch_size);

    float* d_cand_dm = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_cand_dm, total_cands * sizeof(float), stream));

    double *d_f0 = nullptr, *d_fdot = nullptr, *d_fdotdot = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_f0, total_cands * sizeof(double), stream));
    CUDA_CHECK(cudaMallocAsync(&d_fdot, total_cands * sizeof(double), stream));
    CUDA_CHECK(cudaMallocAsync(&d_fdotdot, total_cands * sizeof(double), stream));

    // Candidate parameters are immutable across gulps; upload them once.
    std::vector<float> cand_dm(total_cands);
    std::vector<double> cand_f0(total_cands), cand_fdot(total_cands), cand_fdotdot(total_cands);
    for (int i = 0; i < total_cands; ++i) {
        cand_dm[i] = static_cast<float>(cands[i].dm);
        cand_f0[i] = cands[i].f0;
        cand_fdot[i] = cands[i].fdot;
        cand_fdotdot[i] = cands[i].fdotdot;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_cand_dm, cand_dm.data(), total_cands * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_f0, cand_f0.data(), total_cands * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_fdot, cand_fdot.data(), total_cands * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_fdotdot, cand_fdotdot.data(), total_cands * sizeof(double), cudaMemcpyHostToDevice, stream));
    // Finish the one-time host upload before any reader error can unwind these vectors.
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float* d_subband_out = nullptr;
    size_t subband_out_nbytes = (size_t)batch_size * max_nsub * outgulp * sizeof(float);
    CUDA_CHECK(cudaMallocAsync(&d_subband_out, subband_out_nbytes, stream));

    double *d_phase_start = nullptr, *d_phase_delta = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_phase_start, (size_t)batch_size * outgulp * sizeof(double), stream));
    CUDA_CHECK(cudaMallocAsync(&d_phase_delta, (size_t)batch_size * outgulp * sizeof(double), stream));

    int* d_ndump = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_ndump, batch_size * sizeof(int), stream));

    double *d_last_boundary = nullptr, *d_final_phase = nullptr, *d_final_phaseadded = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_last_boundary, batch_size * sizeof(double), stream));
    CUDA_CHECK(cudaMallocAsync(&d_final_phase, batch_size * sizeof(double), stream));
    CUDA_CHECK(cudaMallocAsync(&d_final_phaseadded, batch_size * sizeof(double), stream));

    for (auto& group : groups) {
        // Resident Candidate State across all candidates
        group.prof_total_bytes = (size_t)group.count * group.nsub * group.nbin * sizeof(double);
        CUDA_CHECK(cudaMallocAsync(&group.d_prof, group.prof_total_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(group.d_prof, 0, group.prof_total_bytes, stream));

        const size_t coverage = (size_t)group.count * group.nbin;
        const size_t coverage_bytes = coverage * sizeof(double);
        CUDA_CHECK(cudaMallocAsync(&group.d_buffer, coverage_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(group.d_buffer, 0, coverage_bytes, stream));

        CUDA_CHECK(cudaMallocAsync(&group.d_weight_sq, coverage_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(group.d_weight_sq, 0, coverage_bytes, stream));
        for (auto& derived : group.derived) {
            const size_t count = (size_t)group.count * derived.nbin;
            CUDA_CHECK(cudaMallocAsync(&derived.d_weight_sq, count * sizeof(double), stream));
            CUDA_CHECK(cudaMemsetAsync(derived.d_weight_sq, 0, count * sizeof(double), stream));
            derived.part_weight_sq.resize((size_t)group.npart * count);
        }

        group.phs_nbytes = (size_t)group.count * group.nsub * sizeof(double);
        CUDA_CHECK(cudaMallocAsync(&group.d_startphs, group.phs_nbytes, stream));
        CUDA_CHECK(cudaMallocAsync(&group.d_phaseadded, group.phs_nbytes, stream));
        CUDA_CHECK(cudaMemsetAsync(group.d_startphs, 0, group.phs_nbytes, stream));
        CUDA_CHECK(cudaMemsetAsync(group.d_phaseadded, 0, group.phs_nbytes, stream));

        group.stats_total_bytes = (size_t)group.count * group.nsub * 8 * sizeof(double);
        CUDA_CHECK(cudaMallocAsync(&group.d_stats, group.stats_total_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(group.d_stats, 0, group.stats_total_bytes, stream));

    }

    // Double-Buffered Pinned Host Memory
    void* h_raw[2] = {nullptr, nullptr};
    if (!cached_reader) {
        CUDA_CHECK(cudaHostAlloc(&h_raw[0], raw_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_raw[1], raw_bytes, cudaHostAllocDefault));
    }
    for (auto& group : groups) {
        const size_t part_trials = (size_t)group.npart * group.count;
        group.part_exposure.resize(part_trials * group.nbin);
        group.part_weight_sq.resize(part_trials * group.nbin);
        group.part_profiles.resize(part_trials * group.nsub * group.nbin);
        group.part_stats.resize(part_trials * group.nsub * 8);
    }

    mkdir(outdir.c_str(), 0755);

    std::cout << "Starting folding of " << total_cands << " candidates across "
              << total_gulps << " gulps ("
              << (cached_reader ? "Native Cache Replay" : "Double-Buffered Async Prefetch")
              << ")...\n";
    auto t0 = std::chrono::high_resolution_clock::now();

    size_t total_samples_processed = 0;

    // Double buffering synchronization primitives
    std::mutex slot_mtx[2];
    std::condition_variable slot_cv[2];
    bool slot_filled[2] = {false, false};
    std::atomic<bool> reader_error{false};
    std::atomic<bool> stop{false};

    // Background asynchronous prefetching thread
    std::thread reader_thread;
    if (!cached_reader) reader_thread = std::thread([&]() {
        try {
        CUDA_CHECK(cudaSetDevice(device_id));
        ObsHeader rfi_header = header;
        rfi_header.nsamples = std::min(header.nsamples, total_gulps * gulp_size);
        std::unique_ptr<RfiGulpReader> clean_reader;
        if (use_iqrm || zerodm || !zap_file.empty())
            clean_reader = std::make_unique<RfiGulpReader>(rfi_header, gulp_size, iqrm_cfg, h_zap_mask,
                use_iqrm, zerodm);
        std::vector<uint8_t> validity;
        if (!clean_reader) validity.resize(padded_samples * header.nchans);
        for (size_t g = 0; g < total_gulps; ++g) {
            int slot = g % 2;
            {
                std::unique_lock<std::mutex> lock(slot_mtx[slot]);
                slot_cv[slot].wait(lock, [&]{ return !slot_filled[slot] || stop.load(); });
            }
            if (stop.load()) break;
            bool read_ok = clean_reader
                ? clean_reader->read(g, reader.get_span(g).padded_samples, static_cast<float*>(h_raw[slot]), nullptr)
                : reader.read_stokes_gulp(g, static_cast<float*>(h_raw[slot]), validity.data());
            if (!read_ok) {
                std::cerr << "Error prefetching folding gulp " << g << std::endl;
                reader_error.store(true);
                std::lock_guard<std::mutex> lock(slot_mtx[slot]);
                slot_filled[slot] = true;
                slot_cv[slot].notify_one();
                break;
            }
            {
                std::lock_guard<std::mutex> lock(slot_mtx[slot]);
                slot_filled[slot] = true;
                slot_cv[slot].notify_one();
            }
        }
        } catch (const std::exception& error) {
            std::cerr << "RFI prefetch failed: " << error.what() << '\n';
            reader_error.store(true);
            for (int slot = 0; slot < 2; ++slot) {
                std::lock_guard<std::mutex> lock(slot_mtx[slot]);
                slot_filled[slot] = true;
                slot_cv[slot].notify_all();
            }
        }
    });

    // 6. Gulp Processing Loop
    for (size_t g = 0; g < total_gulps; ++g) {
        int slot = g % 2;
        const auto& span = reader.get_span(g);

        if (cached_reader) {
            /* Read original-width samples from shared RAM and reconstruct
               the already-detected RFI on the device, without a float
               device-to-host round trip or a second detector pass. */
            if (!cached_reader->prepare(g, span.padded_samples, d_transposed, stream))
                throw std::runtime_error("Cannot replay native RFI cache at gulp " + std::to_string(g));
        } else {
            // Wait until prefetcher delivers gulp in h_raw[slot]
            {
                std::unique_lock<std::mutex> lock(slot_mtx[slot]);
                slot_cv[slot].wait(lock, [&]{ return slot_filled[slot]; });
            }
            if (reader_error.load()) {
                std::cerr << "Reader thread error at folding gulp " << g << std::endl;
                break;
            }
            size_t cur_raw_bytes = span.padded_samples * header.nchans * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(d_stokes_i, h_raw[slot], cur_raw_bytes, cudaMemcpyHostToDevice, stream));
            launch_transpose(d_stokes_i, d_transposed, header.nchans, span.padded_samples, stream);
        }

        int cur_outgulp = static_cast<int>(span.valid_samples / sumNsamp);
        double tlo = static_cast<double>(span.sample_start) * header.tsamp;

        for (auto& group : groups) {
            // Loop over Candidate Batches
            for (int b_start = 0; cur_outgulp > 0 && b_start < group.count; b_start += batch_size) {
                int b_count = std::min(batch_size, group.count - b_start);

                // Subband Dedispersion
                launch_subband_dedisp(
                    d_transposed, d_subband_out, d_delay_table, d_cand_dm + group.first + b_start,
                    header.nchans, group.nsub, b_count, sumNsamp,
                    span.padded_samples, cur_outgulp, reverse_band, stream, use_invDM
                );

                // Phase Planning
                size_t phs_offset = (size_t)b_start * group.nsub;
                launch_make_phase_plan_exact(
                    cur_outgulp, dt_val, tlo,
                    group.d_startphs + phs_offset, group.d_phaseadded + phs_offset,
                    d_f0 + group.first + b_start, d_fdot + group.first + b_start, d_fdotdot + group.first + b_start,
                    group.nsub, b_count,
                    d_phase_start, d_phase_delta, d_ndump, d_last_boundary,
                    d_final_phase, d_final_phaseadded, stream
                );

                // Exact Folding
                size_t prof_offset = (size_t)b_start * group.nsub * group.nbin;
                size_t coverage_offset = (size_t)b_start * group.nbin;
                size_t stats_offset = (size_t)b_start * group.nsub * 8;
                launch_fold_kernel_parallel_exact(
                    d_subband_out, cur_outgulp,
                    group.d_prof + prof_offset, group.nbin,
                    group.d_startphs + phs_offset, group.d_buffer + coverage_offset, group.d_phaseadded + phs_offset,
                    group.d_stats + stats_offset, group.nsub, b_count, cur_outgulp,
                    d_phase_start, d_phase_delta, d_ndump, d_last_boundary,
                    d_final_phase, d_final_phaseadded,
                    (fold_runavg ? 1 : 0), group.d_weight_sq + coverage_offset, stream
                );
                for (auto& derived : group.derived) {
                    launch_fold_weight_sq(d_phase_start, d_phase_delta, cur_outgulp, b_count, derived.nbin,
                                           derived.d_weight_sq + (size_t)b_start * derived.nbin, stream);
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Release slot so reader can immediately prefetch next gulp into h_raw[slot]
        if (!cached_reader) {
            std::lock_guard<std::mutex> lock(slot_mtx[slot]);
            slot_filled[slot] = false;
            slot_cv[slot].notify_one();
        }

        total_samples_processed += (size_t)cur_outgulp * sumNsamp;
        for (auto& group : groups) {
            size_t part_end_gulp = (size_t)(group.current_part + 1) * total_gulps / group.npart;
            if (g + 1 == part_end_gulp)
                finish_fold_subint(group, stream, total_samples_processed * header.tsamp);
        }

        if ((g + 1) % 50 == 0 || g + 1 == total_gulps) {
            auto t_now = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(t_now - t0).count();
            double proc_time_s = total_samples_processed * header.tsamp;
            double x_realtime = (elapsed > 0) ? (proc_time_s / elapsed) : 0.0;
            std::cout << "Progress: [" << (g + 1) << "/" << total_gulps << "] "
                      << std::fixed << std::setprecision(1) << ((g + 1) * 100.0 / total_gulps) << "% | "
                      << "Speed: " << std::setprecision(1) << x_realtime << "x Realtime\r" << std::flush;
        }
    }
    std::cout << std::endl;

    stop.store(true);
    for (int slot = 0; slot < 2; ++slot) {
        std::lock_guard<std::mutex> lock(slot_mtx[slot]);
        slot_cv[slot].notify_all();
    }
    if (reader_thread.joinable()) {
        reader_thread.join();
    }

    if (reader_error.load() || total_samples_processed == 0)
        throw std::runtime_error("No complete downsampled data");
    cached_reader.reset();
    memory_cache.reset();
    for (size_t index = 0; index < groups.size(); ++index) {
        auto& group = groups[index];
        if (group.current_part != group.npart)
            throw std::runtime_error("Incomplete group subintegrations");
        group.edges_file = outdir + (groups.size() == 1 ? "/subint_times.txt" :
            "/subint_times_group" + std::to_string(index) + ".txt");
        std::ofstream edge_out(group.edges_file);
        for (double t : group.time_edges) edge_out << std::setprecision(17) << t << '\n';
        edge_out.close();
        if (!edge_out) throw std::runtime_error("Cannot write subintegration times");
    }


    auto t1 = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(t1 - t0).count();
    double obs_sec = total_samples_processed * header.tsamp;

    std::cout << "\n=================== Folding Complete ===================\n";
    std::cout << "Total Wall Time:      " << std::fixed << std::setprecision(2) << total_sec << " s\n";
    std::cout << "Observation Time:    " << obs_sec << " s\n";
    std::cout << "Processing Speed:    " << (obs_sec / total_sec) << "x Realtime\n";
    std::cout << "Folded Candidates:   " << total_cands << "\n";
    std::cout << "========================================================\n";

    // Profile payload order is [part][subband][bin], as required by prepfold.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::ofstream manifest(outdir + "/folding_manifest.json");
    if (!manifest) throw std::runtime_error("Cannot write folding manifest");
    manifest << "{\"invDM\":" << (use_invDM ? "true" : "false")
             << ",\"rfi_preprocessing\":" << json_string((use_iqrm || zerodm || !zap_file.empty()) ? "gulp-main-v1" : "none")
             << ",\"zerodm_mode\":" << json_string(zerodm ? "legacy" : "off")
             << ",\"iqrm_sigma\":" << iqrm_sigma << ",\"iqrm_radius\":" << effective_iqrm_radius
             << ",\"iqrm_edge\":" << (iqrm_edge ? "true" : "false")
             << ",\"rfi_gulp\":" << gulp_size
             << ",\"refdm\":" << std::setprecision(17) << header.refdm
             << ",\"sample_time_s\":" << dt_val
             << ",\"lowest_channel_mhz\":" << lowest_channel
             << ",\"highest_channel_mhz\":" << highest_channel
             << ",\"channel_width_mhz\":" << std::abs(header.df)
             << ",\"candidate_frame\":" << json_string(candidate_frame)
             << ",\"fold_frame\":\"topo\",\"bary\":" << (use_bary ? "true" : "false")
             << ",\"tepoch\":" << std::setprecision(17) << header.tstart_mjd
             << ",\"bepoch\":" << (use_bary ? bary_context.bepoch : 0.0)
             << ",\"deferred_plots\":" << (defer_plot ? "true" : "false")
             << ",\"screening_stats\":" << (screening_stats ? "true" : "false")
             << ",\"pfd_dm_reference\":" << json_string(use_invDM ? "residual after inverse alignment to fmin" : "raw subbands")
             << ",\"npart\":" << (groups.size() == 1 ? groups[0].npart : 0)
             << ",\"layout_groups\":" << groups.size() << ",\"candidates\":[\n";
    PrepfoldPool prepfold_pool(static_cast<size_t>(pool_size));
    if (run_prepfold) {
        size_t jobs = 0;
        for (const auto& group : groups) jobs += group.count * (1 + group.derived.size());
        std::cout << "[prepfoldzz] " << jobs << " jobs; maximum concurrent processes="
                  << pool_size << "; per-job logs: *.pfd.log\n" << std::flush;
    }
    size_t group_index = 0;
    for (int k = 0; k < total_cands; ++k) {
        if (k >= groups[group_index].first + groups[group_index].count) ++group_index;
        const auto& group = groups[group_index];
        const auto& c = cands[k];
        const int candidate = k - group.first;
        auto primary = make_fold_product(group, candidate, group.nbin, group.part_weight_sq);
        size_t removed_subints = apply_fold_time_clfd(primary.profiles, primary.stats, 0, 1,
                                                     group.npart, group.nsub, group.nbin, clfd_q, clfd_upper);
        const double physical_dm = header.refdm + (use_invDM ? -c.dm : c.dm);
        const double residual_dm = use_invDM ? 0.0 : c.dm;
        const double dm_display_offset = physical_dm - residual_dm;
        std::ostringstream cand_label;
        cand_label.imbue(std::locale::classic());
        cand_label << c.id << "-" << std::fixed << std::setprecision(dm_precision) << c.dm << "-"
                   << std::setprecision(8) << input_cands[k].period;
        std::string cand_str = cand_label.str();

        const bool has_derived = !group.derived.empty();
        const std::string primary_cand_str = has_derived ? (cand_str + "-nbin" + std::to_string(group.nbin)) : cand_str;
        const std::string file_prefix_512 = outdir + "/" + header.basename + "_" + primary_cand_str;
        const std::string prof_file_512 = file_prefix_512 + ".profiles";
        const std::string stats_file_512 = file_prefix_512 + ".stats";
        const std::string pfd_file_512 = file_prefix_512 + ".pfd";
        const std::string bestprof_file_512 = file_prefix_512 + ".pfd.bestprof";
        const std::string png_file_512 = file_prefix_512 + ".pfd.png";

        if (std::filesystem::exists(prof_file_512) || std::filesystem::exists(stats_file_512) || std::filesystem::exists(pfd_file_512))
            throw std::runtime_error("Refusing to overwrite candidate output; use a new outdir");

        struct DerivedFileInfo {
            int nbin = 0;
            std::string label;
            std::string prof_file;
            std::string stats_file;
            std::string pfd_file;
            std::string bestprof_file;
            std::string png_file;
        };
        std::vector<DerivedFileInfo> derived_infos;
        for (const auto& derived : group.derived) {
            DerivedFileInfo dinfo;
            dinfo.nbin = derived.nbin;
            dinfo.label = cand_str + "-nbin" + std::to_string(derived.nbin);
            std::string d_prefix = outdir + "/" + header.basename + "_" + dinfo.label;
            dinfo.prof_file = d_prefix + ".profiles";
            dinfo.stats_file = d_prefix + ".stats";
            dinfo.pfd_file = d_prefix + ".pfd";
            dinfo.bestprof_file = d_prefix + ".pfd.bestprof";
            dinfo.png_file = d_prefix + ".pfd.png";
            if (std::filesystem::exists(dinfo.prof_file) || std::filesystem::exists(dinfo.stats_file) || std::filesystem::exists(dinfo.pfd_file))
                throw std::runtime_error("Refusing to overwrite candidate output; use a new outdir");
            derived_infos.push_back(std::move(dinfo));
        }

        write_fold_product(primary, prof_file_512, stats_file_512);
        for (size_t i = 0; i < group.derived.size(); ++i) {
            const auto& derived = group.derived[i];
            const auto& files = derived_infos[i];
            write_fold_product(make_fold_product(group, candidate, derived.nbin, derived.part_weight_sq, &primary),
                               files.prof_file, files.stats_file);
        }

        const bool fixed_spin = force_nosearch || c.fixed_fold || c.period >= .4;
        const bool coarse_search = c.period < .03;
        const bool short_review = short_window && !fixed_spin && group.npart >= 3 && group.nsub > 1;
        const char* prepfold_mode = fixed_spin ? "nosearch" : (coarse_search ? "coarse" : "fine");
        auto run_one_prepfold = [&](int nbin_val, const std::string& cand_label_str,
                                    const std::string& prof_path, const std::string& stats_path,
                                    const std::string& target_pfd_path) {
            const auto& executable = prepfold_executable;
            double pdot = -c.fdot / (c.f0 * c.f0);
            double pddot = 2.0 * c.fdot * c.fdot / (c.f0 * c.f0 * c.f0) - c.fdotdot / (c.f0 * c.f0);
            auto number = [](double value) { std::ostringstream text; text << std::setprecision(17) << value; return text.str(); };
            std::string rootnm_arg = outdir + "/" + header.basename;
            std::vector<std::string> args = {executable.string(), "-n", std::to_string(group.nsub),
                "-p", std::to_string(group.npart), "-l", std::to_string(nbin_val), "-P", number(c.period),
                "-d", number(use_invDM ? 0.0 : c.dm), "-f", number(c.f0), "-F", rootnm_arg, "-c", cand_label_str,
                "-S", stats_path, "-R", prof_path, "--exposure-stats",
                "-T", number(obs_sec), "-N", std::to_string(total_samples_processed / sumNsamp),
                "-D", number(dt_val), "-C", std::to_string(header.nchans), "-W", number(std::abs(header.df)),
                "-L", number(header.fmin), "-r", header.ra_str, "-e", header.dec_str,
                "-t", number(header.tstart_mjd), "-A", header.telescope,
                "--pdt", number(pdot), "--pddt", number(pddot), "--subint-times", group.edges_file,
                "--dm-display-offset", number(dm_display_offset)};
            if (fixed_spin) args.push_back("--nosearch");
            if (short_review && run_plot && !defer_plot) args.push_back("--short-review");
            args.push_back(coarse_search ? "--coarse" : "--fine");
            if (use_bary) {
                const auto& b = bary_cands[k];
                double bpd = -b.fdot / (b.f0*b.f0);
                double bpdd = 2.0*b.fdot*b.fdot/(b.f0*b.f0*b.f0) - b.fdotdot/(b.f0*b.f0);
                std::ostringstream matrix;
                matrix << std::setprecision(17);
                for (size_t j = 0; j < 9; ++j) {
                    if (j) matrix << ',';
                    matrix << bary_context.topo_to_bary[j];
                }
                args.insert(args.end(), {"-B", "1", "-E", number(bary_context.bepoch),
                    "-X", number(b.period), "--pdb", number(bpd), "--pddb", number(bpdd),
                    "--avgvoverc", number(bary_context.avgvoverc), "--topo-to-bary-matrix", matrix.str()});
            }
            if (!run_plot || defer_plot) args.push_back("--noplot");
            if (ps_only) args.push_back("--ps-only");
            if (search_dm_plot)
                args.insert(args.end(), {use_invDM ? "--inverse-search-dm-plot" : "--search-dm-plot", number(c.dm)});
            else if (nonnegative_dm_plot)
                args.push_back(use_invDM ? "--relative-dm-plot" : "--nonnegative-dm-plot");
            if (screening_stats) args.push_back("--screening-stats");
            prepfold_pool.submit(std::move(args), target_pfd_path);
        };

        if (run_prepfold) {
            run_one_prepfold(group.nbin, primary_cand_str, prof_file_512, stats_file_512, pfd_file_512);
            for (const auto& dinfo : derived_infos) {
                run_one_prepfold(dinfo.nbin, dinfo.label, dinfo.prof_file, dinfo.stats_file, dinfo.pfd_file);
            }
        }

        if (k) manifest << ",\n";
        manifest << "{\"candidate_index\":" << c.id << ",\"candidate_id\":" << c.id + 1
                 << ",\"dm\":" << std::setprecision(17) << c.dm << ",\"period\":" << input_cands[k].period
                 << ",\"nsub\":" << group.nsub << ",\"nbin\":" << group.nbin
                 << ",\"npart\":" << group.npart << ",\"subint_times\":" << json_string(group.edges_file)
                 << ",\"physical_dm\":" << physical_dm
                 << ",\"dm_display_offset\":" << dm_display_offset
                 << ",\"runavg\":" << (fold_runavg ? "true" : "false")
                 << ",\"clfd_q\":" << clfd_q << ",\"clfd_upper\":" << (clfd_upper ? "true" : "false")
                 << ",\"clfd_removed_subints\":" << removed_subints
                 << ",\"prepfold_mode\":" << json_string(prepfold_mode);
        if (short_review) manifest << ",\"short_review\":true";
        manifest << ",\"pfd_dm\":" << residual_dm
                 << ",\"fdot\":" << input_cands[k].fdot << ",\"fdotdot\":" << input_cands[k].fdotdot
                 << ",\"fold_period\":" << c.period << ",\"fold_fdot\":" << c.fdot << ",\"fold_fdotdot\":" << c.fdotdot
                 << ",\"bary_period\":" << (use_bary ? bary_cands[k].period : 0.0)
                 << ",\"bary_fdot\":" << (use_bary ? bary_cands[k].fdot : 0.0)
                 << ",\"bary_fdotdot\":" << (use_bary ? bary_cands[k].fdotdot : 0.0)
                 << ",\"pfd\":" << (run_prepfold ? json_string(pfd_file_512) : "null")
                 << ",\"bestprof\":" << (run_prepfold ? json_string(bestprof_file_512) : "null")
                 << ",\"pfd_png\":" << (run_prepfold && run_plot ? json_string(png_file_512) : "null")
                 << ",\"derived_nbins\":[";
        for (size_t di = 0; di < group.derived.size(); ++di) {
            if (di) manifest << ",";
            manifest << group.derived[di].nbin;
        }
        manifest << "],\"derived_pfds\":[";
        for (size_t di = 0; di < derived_infos.size(); ++di) {
            if (di) manifest << ",";
            manifest << json_string(derived_infos[di].pfd_file);
        }
        manifest << "],\"derived_products\":[";
        for (size_t di = 0; di < derived_infos.size(); ++di) {
            if (di) manifest << ",";
            const auto& dinfo = derived_infos[di];
            manifest << "{\"nbin\":" << dinfo.nbin
                     << ",\"cand_suffix\":" << json_string("-nbin" + std::to_string(dinfo.nbin))
                     << ",\"pfd\":" << (run_prepfold ? json_string(dinfo.pfd_file) : "null")
                     << ",\"bestprof\":" << (run_prepfold ? json_string(dinfo.bestprof_file) : "null")
                     << ",\"pfd_png\":" << (run_prepfold && run_plot ? json_string(dinfo.png_file) : "null")
                     << ",\"prepfold_mode\":\"nosearch\"}";
        }
        manifest << "]}";
    }
    prepfold_pool.finish();
    manifest << "\n]}\n";
    manifest.close();
    if (!manifest) throw std::runtime_error("Failed writing folding manifest");

    // Cleanup
    if (h_raw[0]) CUDA_CHECK(cudaFreeHost(h_raw[0]));
    if (h_raw[1]) CUDA_CHECK(cudaFreeHost(h_raw[1]));
    if (d_stokes_i) CUDA_CHECK(cudaFree(d_stokes_i));
    CUDA_CHECK(cudaFree(d_transposed));
    CUDA_CHECK(cudaFree(d_cand_dm));
    CUDA_CHECK(cudaFree(d_f0));
    CUDA_CHECK(cudaFree(d_fdot));
    CUDA_CHECK(cudaFree(d_fdotdot));
    CUDA_CHECK(cudaFree(d_subband_out));
    CUDA_CHECK(cudaFree(d_phase_start));
    CUDA_CHECK(cudaFree(d_phase_delta));
    CUDA_CHECK(cudaFree(d_ndump));
    CUDA_CHECK(cudaFree(d_last_boundary));
    CUDA_CHECK(cudaFree(d_final_phase));
    CUDA_CHECK(cudaFree(d_final_phaseadded));
    for (auto& group : groups) {
        CUDA_CHECK(cudaFree(group.d_prof));
        CUDA_CHECK(cudaFree(group.d_weight_sq));
        for (auto& derived : group.derived) CUDA_CHECK(cudaFree(derived.d_weight_sq));
        CUDA_CHECK(cudaFree(group.d_buffer));
        CUDA_CHECK(cudaFree(group.d_startphs));
        CUDA_CHECK(cudaFree(group.d_phaseadded));
        CUDA_CHECK(cudaFree(group.d_stats));
    }
    CUDA_CHECK(cudaFree(d_delay_table));
    CUDA_CHECK(cudaStreamDestroy(stream));

    return 0;
}


int main(int argc, char* argv[]) {
    try { return run_main(argc, argv); }
    catch (const std::exception& error) { std::cerr << "Error: " << error.what() << '\n'; return 1; }
}
