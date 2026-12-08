#include "common.h"
#include "header.h"
#include "dm_utils.h"
#include "presto_inf.h"
#include "raw_io.h"
#include "cuda_common.cuh"
#include "iqrm_gpu.cuh"
#include "rfi_preprocess.h"
#include "native_rfi_cache.h"
#include "dedisp_kernel.cuh"
#include "barycentric.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <memory>
#include <future>
#include <cstdio>

#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

void print_usage() {
    std::cout << "Usage: pulsar_dedisp <filename> [options]\n"
              << "Options:\n"
              << "  --dm-min <min>         Minimum DM trial (default: 0.0)\n"
              << "  --dm-max <max>         Maximum DM trial (default: 100.0)\n"
              << "  --ddm <step>           Fixed DM step (overrides adaptive dmlist)\n"
              << "  --dmlist <file>        File containing explicit DM values\n"
              << "  --crafts-dm-grid      Bisect adaptive steps at DM 3–100; 1.2x steps from DM 800\n"
              << "  --gulp <samples>       Gulp size in samples (default: 16384)\n"
              << "  --T <start:end>       Fractional observation window (default: 0:1)\n"
              << "  --num-gulps <N>        Limit number of gulps to process (default: all)\n"
              << "  --sumNsamp <N>         Downsampling factor (default: 1)\n"
              << "  --zerodm               Enable GULP-compatible mean Zero-DM\n"
              << "  --iqrm                 Enable GPU IQRM RFI mitigation\n"
              << "  --iqrm-edge            Supplement IQRM at the band edges (experimental)\n"
              << "  --iqrm-sigma <sig>     IQRM sigma threshold (default: 3.0)\n"
              << "  --iqrm-radius <frac>   IQRM radius fraction (default: 0.10)\n"
              << "  --rad <N>              Exact IQRM radius in channels (1..nchan-1); overrides --iqrm-radius\n"
              << "  --zap <file>           Channel zap list file\n"
              << "  --device <id>          CUDA GPU device ID (default: 0)\n"
              << "  --outdir <dir>         Output directory (default: current directory)\n"
              << "  --mem-cache-out <path> Write the native-width raw and applied RFI cache\n"
              << "  --mem-cache-max-bytes <N> Maximum reserved cache bytes\n"
              << "  --mem-cache-reserve-bytes <N> Host memory to leave available during writes\n"
              << "  --invDM                Inverse (reverse) dedispersion mode.\n"
              << "                         For data coherently dedispersed to DM_0, this applies\n"
              << "                         delays with reversed sign so that DM trials remove the\n"
              << "                         over-dedispersion rather than adding more correction.\n"
              << "                         The DM trial values still go into the .inf files as-is;\n"
              << "                         the true DM is (DM_0 - trial_DM).\n"
              << "  --bary                 Apply PRESTO/ERFA barycentric time resampling to DAT outputs.\n"
              << "  --dm-precision         Enable 8-decimal high DM precision mode (default: 2 decimals)\n"
              << "  -h, --help             Show this help message\n";
}

void write_all(int fd, const void* data, size_t bytes) {
    const char* cursor = static_cast<const char*>(data);
    while (bytes) {
        ssize_t count = ::write(fd, cursor, bytes);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("Failed writing DAT output");
        cursor += count;
        bytes -= static_cast<size_t>(count);
    }
}

int run_main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string filename = "";
    double dm_min = 0.0, dm_max = 100.0, ddm = -1.0;
    std::string dmlist_file = "";
    std::string zap_file = "";
    std::string outdir = ".";
    std::string mem_cache_out;
    uint64_t mem_cache_max_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t mem_cache_reserve_bytes = 0;
    size_t gulp_size = 16384;
    size_t num_gulps = 0;
    int sumNsamp = 1;
    std::string time_window = "0:1";
    bool zerodm = false;
    bool use_iqrm = false, iqrm_edge = false;
    int iqrm_rad_channels = 0;
    float iqrm_sigma = 3.0f;
    float iqrm_radius = 0.10f;
    double tpulse = 0.5e-3, sparseness = 0.8;
    bool piecewise_uniform = false;
    bool crafts_grid = false;
    bool use_invDM = false;
    bool use_bary = false;
    int dm_precision = 2;
    int device_id = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--dm-min" && i + 1 < argc) {
            dm_min = std::stod(argv[++i]);
        } else if (arg == "--dm-max" && i + 1 < argc) {
            dm_max = std::stod(argv[++i]);
        } else if (arg == "--ddm" && i + 1 < argc) {
            ddm = std::stod(argv[++i]);
        } else if (arg == "--dmlist" && i + 1 < argc) {
            dmlist_file = argv[++i];
        } else if (arg == "--gulp" && i + 1 < argc) {
            gulp_size = std::stoul(argv[++i]);
        } else if (arg == "--num-gulps" && i + 1 < argc) {
            num_gulps = std::stoul(argv[++i]);
        } else if (arg == "--T" && i + 1 < argc) {
            time_window = argv[++i];
        } else if (arg == "--sumNsamp" && i + 1 < argc) {
            sumNsamp = std::stoi(argv[++i]);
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
        } else if (arg == "--tpulse" && i + 1 < argc) {
            tpulse = std::stod(argv[++i]);
        } else if (arg == "--sparseness" && i + 1 < argc) {
            sparseness = std::stod(argv[++i]);
        } else if (arg == "--piecewise-uniform") {
            piecewise_uniform = true;
        } else if (arg == "--crafts-dm-grid") {
            crafts_grid = true;
        } else if (arg == "--zap" && i + 1 < argc) {
            zap_file = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            device_id = std::stoi(argv[++i]);
        } else if (arg == "--outdir" && i + 1 < argc) {
            outdir = argv[++i];
        } else if (arg == "--mem-cache-out" && i + 1 < argc) {
            mem_cache_out = argv[++i];
        } else if ((arg == "--mem-cache-max-bytes" || arg == "--mem-cache-reserve-bytes") && i + 1 < argc) {
            size_t consumed = 0;
            std::string value = argv[++i];
            const uint64_t bytes = std::stoull(value, &consumed);
            if (value.empty() || value[0] == '-' || consumed != value.size())
                throw std::runtime_error("Invalid native cache byte reservation");
            if (arg == "--mem-cache-max-bytes") {
                if (!bytes) throw std::runtime_error("Native cache requires positive capacity");
                mem_cache_max_bytes = bytes;
            } else mem_cache_reserve_bytes = bytes;
        } else if (arg == "--invDM") {
            use_invDM = true;
        } else if (arg == "--bary") {
            use_bary = true;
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

    if (gulp_size == 0 || sumNsamp <= 0 || gulp_size % sumNsamp != 0 ||
        gulp_size > (size_t)std::numeric_limits<int>::max() || device_id < 0 ||
        !std::isfinite(dm_min) || !std::isfinite(dm_max) || dm_min < 0 || dm_max < 0 ||
        !std::isfinite(ddm) || !std::isfinite(tpulse) || tpulse < 0 ||
        !std::isfinite(sparseness) || sparseness <= 0 ||
        (iqrm_edge && !use_iqrm) || !std::isfinite(iqrm_sigma) || iqrm_sigma <= 0 ||
        !std::isfinite(iqrm_radius) || iqrm_radius <= 0 || iqrm_radius >= 1)
        throw std::runtime_error("Invalid DM, gulp, downsampling, IQRM or device parameter");
    outdir = std::filesystem::absolute(outdir).string();
    std::filesystem::create_directories(outdir);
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
    select_time_window(header, time_window);
    header.print();
    IqrmConfig iqrm_cfg;
    iqrm_cfg.radius_frac = iqrm_radius;
    iqrm_cfg.radius_channels = iqrm_rad_channels;
    iqrm_cfg.nsigma = iqrm_sigma;
    iqrm_cfg.edge_supplement = iqrm_edge;
    const int effective_iqrm_radius = iqrm_radius_channels(header.nchans, iqrm_cfg);
    if (use_iqrm) std::cout << "IQRM effective radius: " << effective_iqrm_radius
        << " channels (" << (iqrm_rad_channels ? "explicit --rad" : "radius fraction") << ")\n";
    if (iqrm_edge) std::cout << "IQRM experimental band-edge supplement enabled\n";

    // 1. Build DM list
    std::vector<double> dmlist;
    if (!dmlist_file.empty()) {
        std::ifstream in(dmlist_file);
        if (!in) throw std::runtime_error("Cannot open DM list " + dmlist_file);
        double val;
        while (in >> val) dmlist.push_back(val);
        if (!in.eof()) throw std::runtime_error("Invalid token in DM list");
        std::cout << "Loaded " << dmlist.size() << " DM values from " << dmlist_file << std::endl;
    } else if (ddm > 0.0) {
        dmlist = build_fixed_dm_list(dm_min, dm_max, ddm);
    } else {
        dmlist = build_adaptive_dm_list(dm_min, dm_max, header.tsamp, header.fmin, header.fmax,
                                        header.df, tpulse, sparseness, piecewise_uniform, crafts_grid);
        if (crafts_grid) std::cout << "CRAFTS adaptive DM grid: half steps at 3 <= DM < 100, 1.2x steps at DM >= 800\n";
    }

    if (dmlist.empty()) {
        std::cerr << "Error: DM list is empty!\n";
        return 1;
    }

    for (double dm : dmlist)
        if (!std::isfinite(dm) || dm < 0 || dm > std::numeric_limits<float>::max())
            throw std::runtime_error("DM must be finite, nonnegative, and representable");
    if (dmlist.size() > 65535) throw std::runtime_error("At most 65535 DM trials per invocation");
    std::sort(dmlist.begin(), dmlist.end());
    if (std::adjacent_find(dmlist.begin(), dmlist.end()) != dmlist.end())
        throw std::runtime_error("Duplicate DM trials are not allowed");
    int ndms = static_cast<int>(dmlist.size());
    std::cout << "Generated " << ndms << " DM trials: ["
              << format_dm_label(dmlist.front(), dm_precision) << " ... "
              << format_dm_label(dmlist.back(), dm_precision) << "] cm^-3 pc\n";

    // Keep the established unit-downsampling tuning. On Ampere, adjacent
    // DMs also benefit from shared cache lines when summing raw samples.
    const int arch = 10 * prop.major + prop.minor;
    int dm_group = sumNsamp == 1 ? (ndms >= 1024 && (arch == 60 || arch == 86) ? 8 : 1) : 0;
    if (arch == 86 && (sumNsamp == 2 || sumNsamp == 4 || sumNsamp == 8) && ndms >= 128)
        dm_group = 8;
    if (const char* setting = std::getenv("PISCES_DEDISP_DM_GROUP")) {
        dm_group = std::atoi(setting);
        if (dm_group != 0 && dm_group != 1 && dm_group != 2 && dm_group != 4 && dm_group != 8)
            throw std::invalid_argument("PISCES_DEDISP_DM_GROUP must be 0, 1, 2, 4 or 8");
    }
    if (sumNsamp > 32 || (sumNsamp & (sumNsamp - 1))) dm_group = 0;
    std::cout << "Dedispersion DM accumulators per thread: " << std::max(1, dm_group)
              << (dm_group == 0 && sumNsamp != 1 ? " (legacy time-first grid)" : "") << '\n';

    // 2. Compute Delay Table
    std::vector<float> delay_table;
    if (use_invDM) {
        // Inverse dedispersion: reference is fmin, delays increase toward high freq
        compute_inverse_dm_delay_table(header.fchannel, header.tsamp, header.fmin, delay_table);
        std::cout << "Inverse dedispersion mode: reference frequency = "
                  << std::fixed << std::setprecision(3) << header.fmin << " MHz (lowest)\n";
    } else {
        // Normal dedispersion: reference is fmax, delays increase toward low freq
        compute_dm_delay_table(header.fchannel, header.tsamp, header.fmax, delay_table);
    }
    const float max_dm = static_cast<float>(dmlist.back());
    float max_delay_float = 0.0f;
    for (float factor : delay_table) {
        float delay = max_dm * factor;
        if (!std::isfinite(delay) || delay < 0 || delay >= std::numeric_limits<int>::max() - 2.)
            throw std::runtime_error("Dispersion delay exceeds supported sample range");
        max_delay_float = std::max(max_delay_float, delay);
    }
    const float padded_max_dm = std::nextafter(max_dm, INFINITY);
    const size_t max_delay = (std::isfinite(padded_max_dm)
        ? compute_max_delay_samples(padded_max_dm, delay_table)
        : static_cast<size_t>(std::ceil(max_delay_float))) + 1;
    std::cout << "Max Dispersion Delay: " << max_delay << " samples ("
              << std::setprecision(4) << (max_delay * header.tsamp) << " s)\n";

    // 3. Initialize RawReader
    RawReader reader(header, gulp_size, max_delay);
    if (!reader.open()) {
        std::cerr << "Error opening data reader for " << filename << std::endl;
        return 1;
    }

    size_t total_gulps = reader.get_total_gulps();
    if (num_gulps > 0 && num_gulps < total_gulps) {
        total_gulps = num_gulps;
    }
    size_t padded_samples = reader.get_max_padded_samples();
    if (padded_samples > (size_t)std::numeric_limits<int>::max())
        throw std::runtime_error("Padded gulp exceeds kernel index range");
    int outgulp = static_cast<int>(gulp_size / sumNsamp);
    std::cout << "Pipeline Plan: " << total_gulps << " gulps | gulp_size=" << gulp_size
              << " | padded=" << padded_samples << " | sumNsamp=" << sumNsamp
              << " | outgulp=" << outgulp << std::endl;

    // 4. Load zap channels if present
    std::vector<int> h_zap_mask = load_rfi_zap(zap_file, header.nchans);
    int valid_chan_count = std::count(h_zap_mask.begin(), h_zap_mask.end(), 0);
    if (valid_chan_count <= 0) throw std::runtime_error("All channels are zapped");

    // Build one time-remapping plan before any DAT sample is written.
    const size_t topo_samples = (std::min(header.nsamples, total_gulps * gulp_size) / sumNsamp) & ~size_t(1);
    BarycentricGrid bary_grid;
    std::vector<BarycentricEvent> bary_events;
    BarycentricResampleResult bary_result;
    std::vector<BarycentricStream> bary_streams;
    const double reference_frequency = use_invDM ? header.fmin : header.fmax;
    if (use_bary) {
        bary_grid = make_barycentric_grid(header, topo_samples * header.tsamp * sumNsamp);
        bary_events = barycentric_events(bary_grid.topo_mjd, bary_grid.bary_mjd,
                                         header.tsamp * sumNsamp, topo_samples);
        bary_streams.reserve(ndms);
        for (int i = 0; i < ndms; ++i)
            bary_streams.emplace_back(topo_samples, header.tsamp * sumNsamp, bary_events);
    }

    // 5. Allocate Device Memory
    cudaStream_t stream;
    // RFI prefetch uses the default stream and has its own GPU workspace.
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    float *d_delay_table = nullptr, *d_dm_table = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_delay_table, header.nchans * sizeof(float), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_delay_table, delay_table.data(), header.nchans * sizeof(float), cudaMemcpyHostToDevice, stream));

    std::vector<float> dmlist_f32(dmlist.begin(), dmlist.end());
    CUDA_CHECK(cudaMallocAsync(&d_dm_table, ndms * sizeof(float), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_dm_table, dmlist_f32.data(), ndms * sizeof(float), cudaMemcpyHostToDevice, stream));



    // Allocate GPU workspaces
    size_t raw_bytes = padded_samples * header.nchans * sizeof(float);
    const bool preprocess = use_iqrm || zerodm || !zap_file.empty();
    const char* resident_setting = std::getenv("PISCES_DEDISP_RESIDENT");
    const bool request_resident = resident_setting
        ? std::atoi(resident_setting) != 0 : arch == 60 || arch == 61 || arch == 75 || arch == 86;
    const size_t processed_samples = std::min(header.nsamples, total_gulps * gulp_size);
    std::unique_ptr<NativeRfiCacheWriter> memory_cache;
    if (!mem_cache_out.empty()) {
        /* Without RFI, a limited prefix can still read real samples beyond
           its boundary. Do not replace those samples with cache padding. */
        if (!preprocess && processed_samples != header.nsamples)
            throw std::runtime_error("Native cache requires RFI or the full selected window");
        memory_cache = std::make_unique<NativeRfiCacheWriter>(
            mem_cache_out, header, gulp_size, processed_samples, preprocess,
            zerodm, h_zap_mask, iqrm_cfg, use_iqrm, mem_cache_max_bytes, mem_cache_reserve_bytes);
        if (!preprocess) reader.set_cache_writer(memory_cache.get());
        std::cout << "Native RFI cache: streaming " << processed_samples
                  << " actual samples at the original bit depth\n";
    }
    // At most one following output gulp is prefetched while the current one
    // is read by the GPU. Keep room for its entire rounded-up lookahead.
    const size_t ring_capacity = ((padded_samples + gulp_size - 1) / gulp_size + 1) * gulp_size;
    const size_t whole_pitch = processed_samples + max_delay;
    const size_t ring_samples = whole_pitch > 2 * ring_capacity ? ring_capacity : 0;
    const size_t resident_pitch = ring_samples ? 2 * ring_samples : whole_pitch;
    bool resident = false;
    if (request_resident && preprocess && total_gulps > 1 && header.nchans <= 65535 &&
        (arch == 86 || (total_gulps == reader.get_total_gulps() &&
                        total_gulps <= 8 && max_delay >= gulp_size) || resident_setting)) {
        size_t free_bytes, total_bytes;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        resident = resident_pitch <= free_bytes / 2 / sizeof(float) / header.nchans;
    }
    if (resident)
        std::cout << "Dedispersion: reusing GPU-resident RFI-cleaned samples ("
                  << (ring_samples ? "sliding buffer" : "whole window") << ")\n";

    float* d_stokes_i = nullptr;
    if (!resident) CUDA_CHECK(cudaMallocAsync(&d_stokes_i, raw_bytes, stream));

    float* d_transposed = nullptr;
    const size_t transposed_bytes = resident
        ? resident_pitch * header.nchans * sizeof(float) : raw_bytes;
    CUDA_CHECK(cudaMallocAsync(&d_transposed, transposed_bytes, stream));

    float* d_dedisp_out = nullptr;
    size_t dedisp_out_nbytes = (size_t)ndms * outgulp * sizeof(float);
    CUDA_CHECK(cudaMallocAsync(&d_dedisp_out, dedisp_out_nbytes, stream));



    // Allocate Double-Buffered Pinned Host Memory
    void* h_raw[2] = {nullptr, nullptr};
    if (!resident) {
        CUDA_CHECK(cudaHostAlloc(&h_raw[0], raw_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_raw[1], raw_bytes, cudaHostAllocDefault));
    }
    const size_t WRITE_BUFFER_GULPS = 8;
    // Short topocentric observations can write directly from pinned output,
    // avoiding a second copy of every complete DM series on the host.
    const bool direct_write = !use_bary && total_gulps <= WRITE_BUFFER_GULPS;
    std::vector<std::vector<float>> write_buffers(direct_write ? 0 : ndms);
    for (auto& buffer : write_buffers) buffer.reserve(WRITE_BUFFER_GULPS * outgulp);

    float* h_dedisp_out[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaHostAlloc(&h_dedisp_out[0], dedisp_out_nbytes, cudaHostAllocDefault));
    // Use a second slot for short, topocentric series so a DAT write can run
    // while CUDA fills the other slot. Bound the extra pinned allocation.
    if (direct_write && total_gulps > 1 && dedisp_out_nbytes <= (512u << 20)) {
        const auto status = cudaHostAlloc(&h_dedisp_out[1], dedisp_out_nbytes, cudaHostAllocDefault);
        if (status == cudaErrorMemoryAllocation)
            cudaGetLastError();
        else
            CUDA_CHECK(status);
    }

    for (const auto& name : {"datfiles.txt", "inffiles.txt", "dmlist.txt", "dmlist_exact.txt"})
        if (std::filesystem::exists(std::filesystem::path(outdir) / name))
            throw std::runtime_error("Output manifests already exist; use a fresh outdir");
    // 6. Open output files and create PRESTO .inf files
    mkdir(outdir.c_str(), 0755);
    std::vector<int> dat_fds(ndms, -1);
    std::vector<std::string> inf_paths(ndms), dat_paths(ndms);


    std::string dmlist_out_path = outdir + "/dmlist.txt";
    std::ofstream dmlist_out(dmlist_out_path);
    std::ofstream dmlist_exact_out(outdir + "/dmlist_exact.txt");
    std::string datlist_out_path = outdir + "/datfiles.txt";
    std::ofstream datlist_out(datlist_out_path);
    std::string inflist_out_path = outdir + "/inffiles.txt";
    std::ofstream inflist_out(inflist_out_path);

    if (!dmlist_out || !dmlist_exact_out || !datlist_out || !inflist_out) throw std::runtime_error("Cannot write output manifests");
    for (int i = 0; i < ndms; ++i) {
        dmlist_out << format_dm_label(dmlist[i], dm_precision) << "\n";
        dmlist_exact_out << std::setprecision(17) << dmlist[i] << "\n";
        std::ostringstream prefix;
        prefix << outdir << "/" << header.basename << format_dm_trial_suffix(i, dmlist[i], dm_precision);
        inf_paths[i] = prefix.str() + ".inf";
        dat_paths[i] = prefix.str() + ".dat";
        if (std::filesystem::exists(dat_paths[i]) || std::filesystem::exists(inf_paths[i]))
            throw std::runtime_error("Refusing to overwrite existing DM outputs; use a new outdir");
        int fd = ::open(dat_paths[i].c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (fd < 0) throw std::runtime_error("Cannot create DAT output " + dat_paths[i]);
        dat_fds[i] = fd;
        datlist_out << dat_paths[i] << "\n";
        inflist_out << inf_paths[i] << "\n";
    }
    dmlist_out.close();
    dmlist_exact_out.close();
    datlist_out.close();
    inflist_out.close();
    if (!dmlist_out || !dmlist_exact_out || !datlist_out || !inflist_out)
        throw std::runtime_error("Failed writing DM output manifests");

    const char* timing_flag = std::getenv("DEDISP_TIMING_DEBUG");
    const bool timing = timing_flag && std::strcmp(timing_flag, "1") == 0;
    using TimingClock = std::chrono::steady_clock;
    auto elapsed = [](TimingClock::time_point start) {
        return std::chrono::duration<double>(TimingClock::now() - start).count();
    };
    double reader_seconds = 0.0, input_wait_seconds = 0.0;
    double writer_seconds = 0.0, writer_wait_seconds = 0.0;
    enum TransferStage { Upload, Transpose, Dedisperse, Download, GpuEnd };
    std::array<cudaEvent_t, GpuEnd + 1> events{};
    std::array<double, GpuEnd> gpu_seconds{};
    if (timing)
        for (auto& event : events) CUDA_CHECK(cudaEventCreate(&event));
    auto mark_stage = [&](TransferStage stage) {
        if (timing) CUDA_CHECK(cudaEventRecord(events[stage], stream));
    };

    std::cout << "Starting processing of " << total_gulps << " gulps (Double-Buffered Async Prefetch)...\n";
    auto t0 = std::chrono::high_resolution_clock::now();

    size_t total_samples_processed = 0;

    // Double buffering synchronization primitives
    std::mutex slot_mtx[2];
    std::condition_variable slot_cv[2];
    bool slot_filled[2] = {false, false};
    std::atomic<bool> reader_error{false};
    std::atomic<bool> stop{false};
    std::vector<double> detector_fractions(header.nchans, 0.0);

    // Make the resident allocation visible to the preprocessing stream.
    if (resident) CUDA_CHECK(cudaStreamSynchronize(stream));
    // Background asynchronous prefetching thread
    std::thread reader_thread([&]() {
        try {
        CUDA_CHECK(cudaSetDevice(device_id));
        ObsHeader rfi_header = header;
        rfi_header.nsamples = processed_samples;
        std::unique_ptr<RfiGulpReader> clean_reader;
        if (preprocess)
            clean_reader = std::make_unique<RfiGulpReader>(rfi_header, gulp_size, iqrm_cfg, h_zap_mask,
                use_iqrm, zerodm, RfiGulpReader::RawSink{}, 0, memory_cache.get());
        for (size_t g = 0; g < total_gulps; ++g) {
            int slot = g % 2;
            {
                std::unique_lock<std::mutex> lock(slot_mtx[slot]);
                slot_cv[slot].wait(lock, [&]{ return !slot_filled[slot] || stop.load(); });
            }
            if (stop.load()) break;
            auto read_start = TimingClock::now();
            const auto& span = reader.get_span(g);
            bool read_ok;
            if (resident)
                read_ok = clean_reader->prepare_resident(span.sample_start + span.padded_samples,
                                                        d_transposed, resident_pitch, ring_samples);
            else if (clean_reader)
                read_ok = clean_reader->read(g, span.padded_samples, static_cast<float*>(h_raw[slot]), nullptr);
            else
                read_ok = reader.read_stokes_gulp(g, static_cast<float*>(h_raw[slot]));
            if (timing) reader_seconds += elapsed(read_start);
            if (!read_ok) {
                std::cerr << "Error prefetching gulp " << g << std::endl;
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
        if (clean_reader) detector_fractions = clean_reader->detector_fractions();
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

    std::future<void> dat_write;
    auto wait_dat_write = [&]() {
        if (!dat_write.valid()) return;
        auto wait_start = TimingClock::now();
        try {
            dat_write.get();
        } catch (const std::exception& error) {
            std::cerr << "DAT write failed: " << error.what() << '\n';
            reader_error.store(true);
        }
        if (timing) writer_wait_seconds += elapsed(wait_start);
    };

    // GPU Processing Loop (Main thread consumes prefetched gulps)
    for (size_t g = 0; g < total_gulps; ++g) {
        int slot = g % 2;
        const auto& span = reader.get_span(g);

        // Wait until prefetcher delivers gulp in h_raw[slot]
        auto input_wait_start = TimingClock::now();
        {
            std::unique_lock<std::mutex> lock(slot_mtx[slot]);
            slot_cv[slot].wait(lock, [&]{ return slot_filled[slot]; });
        }
        if (timing) input_wait_seconds += elapsed(input_wait_start);
        if (reader_error.load()) {
            std::cerr << "Reader thread error at gulp " << g << std::endl;
            break;
        }

        mark_stage(Upload);
        if (!resident) {
            const size_t bytes = span.padded_samples * header.nchans * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(d_stokes_i, h_raw[slot], bytes, cudaMemcpyHostToDevice, stream));
        }
        mark_stage(Transpose);
        float* input = d_transposed;
        size_t pitch = span.padded_samples;
        if (resident) {
            input += ring_samples ? span.sample_start % ring_samples : span.sample_start;
            pitch = resident_pitch;
            const int available = std::min(span.padded_samples, processed_samples - span.sample_start);
            launch_dedisp_reflection(input, header.nchans, pitch, available, span.valid_samples,
                                     gulp_size, span.padded_samples, stream);
        } else {
            launch_transpose(d_stokes_i, input, header.nchans, span.padded_samples, stream);
        }

        // Dedisperse
        mark_stage(Dedisperse);
        int cur_outgulp = static_cast<int>(span.valid_samples / sumNsamp);
        if (cur_outgulp > 0) launch_dedisp_search(
            input, d_dedisp_out, d_delay_table, d_dm_table,
            header.nchans, ndms, sumNsamp, pitch, max_delay, cur_outgulp, stream, dm_group
        );

        // D2H. The alternate slot is free: the previous iteration waited for
        // the DAT writer before handing it a new slot.
        mark_stage(Download);
        float* output = h_dedisp_out[h_dedisp_out[1] ? slot : 0];
        size_t cur_dedisp_bytes = (size_t)ndms * cur_outgulp * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(output, d_dedisp_out, cur_dedisp_bytes, cudaMemcpyDeviceToHost, stream));
        mark_stage(GpuEnd);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (timing) {
            for (size_t stage = 0; stage < gpu_seconds.size(); ++stage) {
                float milliseconds = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&milliseconds, events[stage], events[stage + 1]));
                gpu_seconds[stage] += milliseconds / 1000.0;
            }
        }

        // Release slot so reader can immediately prefetch next gulp into h_raw[slot]
        {
            std::lock_guard<std::mutex> lock(slot_mtx[slot]);
            slot_filled[slot] = false;
            slot_cv[slot].notify_one();
        }

        auto write_gulp = [&, output, cur_outgulp, g, processed = total_samples_processed]() {
            auto write_start = TimingClock::now();
            for (int i = 0; i < ndms; ++i) {
                const float* trial_data = output + (size_t)i * cur_outgulp;
                size_t count = static_cast<size_t>(cur_outgulp);
                if (!direct_write) {
                    auto& buffer = write_buffers[i];
                    if (use_bary) {
                        const size_t consumed = processed / sumNsamp;
                        count = std::min(count, topo_samples - std::min(topo_samples, consumed));
                        bary_streams[i].append(trial_data, count, g + 1 == total_gulps, buffer);
                    } else {
                        buffer.insert(buffer.end(), trial_data, trial_data + count);
                    }
                    if (buffer.size() < WRITE_BUFFER_GULPS * outgulp && g + 1 != total_gulps) continue;
                    trial_data = buffer.data();
                    count = buffer.size();
                }
                write_all(dat_fds[i], trial_data, count * sizeof(float));
                if (!direct_write) write_buffers[i].clear();
            }
            if (timing) writer_seconds += elapsed(write_start);
        };
        wait_dat_write();
        if (reader_error.load()) break;
        try {
            if (h_dedisp_out[1])
                dat_write = std::async(std::launch::async, write_gulp);
            else
                write_gulp();
        } catch (const std::exception& error) {
            std::cerr << "DAT write failed: " << error.what() << '\n';
            reader_error.store(true);
            break;
        }

        total_samples_processed += (size_t)cur_outgulp * sumNsamp;
        if (stop.load()) break;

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
    wait_dat_write();
    std::cout << std::endl;

    stop.store(true);
    for (int slot = 0; slot < 2; ++slot) {
        std::lock_guard<std::mutex> lock(slot_mtx[slot]);
        slot_cv[slot].notify_all();
    }
    if (reader_thread.joinable()) {
        reader_thread.join();
    }

    // PRESTO .dat is float32 real intensity; realfft requires an even sample count.
    // Drop only the final downsampled bin, preserving every earlier time stamp/value.
    const size_t output_samples = total_samples_processed / sumNsamp;
    if (!use_bary && !reader_error.load() && output_samples % 2 != 0) {
        const off_t output_bytes = static_cast<off_t>((output_samples - 1) * sizeof(float));
        for (int fd : dat_fds) {
            if (::ftruncate(fd, output_bytes) != 0) reader_error.store(true);
        }
        total_samples_processed -= static_cast<size_t>(sumNsamp);
        std::cout << "FFT alignment: dropped final downsampled bin; "
                  << output_samples - 1 << " real float32 samples per DAT\n";
    }

    // The remapped samples are already in DAT; no post-write correction pass.
    if (use_bary && !reader_error.load()) {
        bary_result = bary_streams.front().result();
        for (const auto& stream : bary_streams)
            if (stream.result().output_samples != bary_result.output_samples)
                throw std::runtime_error("Barycentric DM trials have unequal lengths");
        total_samples_processed = bary_result.output_samples * sumNsamp;
        std::cout << "Barycentric resampling during dedispersion: inserted=" << bary_result.inserted
                  << " deleted=" << bary_result.deleted
                  << " alignment_padding=" << bary_result.alignment_padding
                  << " output_samples=" << bary_result.output_samples << '\n';
    }

    // Update .inf files with actual processed samples and corrected epochs.
    auto inf_start = TimingClock::now();
    for (int i = 0; i < ndms; ++i) {
        ObsHeader inf_header = header;
        if (use_bary && !bary_grid.bary_mjd.empty()) {
            const double frequency = reference_frequency * (1.0 + bary_grid.avg_voverc);
            const double signed_dm = use_invDM ? -dmlist[i] : dmlist[i];
            const double dispersion_delay = signed_dm / (0.000241 * frequency * frequency);
            inf_header.tstart_mjd = bary_grid.bary_mjd.front() - dispersion_delay / 86400.0;
        }
        if (!reader_error.load() && total_samples_processed > 0 &&
            !write_presto_inf(inf_header, dmlist[i], sumNsamp, inf_paths[i], total_samples_processed, use_bary))
            reader_error.store(true);
    }

    if (reader_error.load() || total_samples_processed == 0) {
        std::cerr << "Dedispersion failed; partial outputs must not be searched.\n";
        for (int fd : dat_fds) if (fd >= 0) ::close(fd);
        ::unlink(datlist_out_path.c_str()); ::unlink(inflist_out_path.c_str());
        return 1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration<double>(t1 - t0).count();
    double obs_sec = total_samples_processed * header.tsamp;

    if (timing) {
        std::cout << std::fixed << std::setprecision(3)
                  << "[dedisp_timing] prefetch_s=" << reader_seconds
                  << " prefetch_wait_s=" << input_wait_seconds
                  << " upload_s=" << gpu_seconds[Upload]
                  << " transpose_s=" << gpu_seconds[Transpose]
                  << " kernel_s=" << gpu_seconds[Dedisperse]
                  << " download_s=" << gpu_seconds[Download]
                  << " dat_write_s=" << writer_seconds
                  << " dat_wait_s=" << writer_wait_seconds
                  << " inf_s=" << elapsed(inf_start) << '\n';
        for (auto event : events) CUDA_CHECK(cudaEventDestroy(event));
    }

    std::cout << "\n=================== Dedispersion Complete ===================\n";
    if (use_invDM) std::cout << "Mode:                Inverse (reverse) dedispersion\n";
    if (use_bary)  std::cout << "Barycentered:        Yes\n";
    std::cout << "Total Wall Time:      " << std::fixed << std::setprecision(2) << total_sec << " s\n";
    std::cout << "Observation Time:    " << obs_sec << " s\n";
    std::cout << "Processing Speed:    " << (obs_sec / total_sec) << "x Realtime\n";
    std::cout << "Output Files:        " << ndms << " .dat and .inf files in " << outdir << "\n";
    std::cout << "============================================================\n";

    // Cleanup
    bool close_error = false;
    for (int fd : dat_fds) {
        if (fd >= 0 && ::close(fd) != 0) close_error = true;
    }
    if (close_error) {
        std::cerr << "Failed closing DAT outputs\n";
        ::unlink(datlist_out_path.c_str()); ::unlink(inflist_out_path.c_str());
    }

    if (!close_error) {
        const std::string generated_zap = outdir + "/" + header.basename + "_zap.chans";
        std::ofstream zap_output(generated_zap);
        size_t zap_count = 0;
        for (int c = 0; c < header.nchans; ++c) {
            // Match GULP's final persistent-zap threshold, distinct from its
            // 70% online replacement threshold. Use detector evidence only.
            if (h_zap_mask[c] || detector_fractions[c] >= 0.9) {
                if (zap_count++) zap_output << ',';
                zap_output << c;
            }
        }
        zap_output << '\n'; zap_output.close();
        if (!zap_output) throw std::runtime_error("Cannot write persistent channel zap list");
        std::ofstream frame(outdir + "/dedispersion_frame.json");
        frame << std::setprecision(17)
              << "{\"format_version\":1,\"frame\":\"" << (use_bary ? "bary" : "topo")
              << "\",\"method\":\"" << (use_bary ? "presto-erfa-insert-delete-v1" : "none")
              << "\",\"applied\":" << (use_bary ? "true" : "false")
              << ",\"placement\":\"dedispersion-output-stream\""
              << ",\"topo_epoch_mjd\":" << header.tstart_mjd
              << ",\"bary_epoch_mjd\":" << (use_bary ? bary_grid.bary_mjd.front() : header.tstart_mjd)
              << ",\"avg_voverc\":" << (use_bary ? bary_grid.avg_voverc : 0.0)
              << ",\"input_samples\":" << topo_samples
              << ",\"output_samples\":" << total_samples_processed / sumNsamp
              << ",\"inserted_samples\":" << bary_result.inserted
              << ",\"deleted_samples\":" << bary_result.deleted
              << ",\"alignment_padding\":" << bary_result.alignment_padding
              << ",\"dm_epoch_reference\":\"signed-trial-dm-at-reference-to-infinite-frequency\""
              << ",\"reference_frequency_mhz\":" << reference_frequency
              << ",\"high_channel_mhz\":" << header.fmax
              << ",\"epoch_dm_sign\":" << (use_invDM ? -1 : 1)
              << ",\"generated_zap_path\":" << std::quoted(generated_zap)
              << ",\"persistent_zap_threshold\":0.9,\"detector_fractions\":[";
        for (int c = 0; c < header.nchans; ++c) {
            if (c) frame << ',';
            frame << detector_fractions[c];
        }
        frame << "],\"events\":[";
        for (size_t i = 0; i < bary_events.size(); ++i) {
            if (i) frame << ',';
            frame << '[' << bary_events[i].sample << ',' << bary_events[i].direction << ']';
        }
        frame << "]}\n"; frame.close();
        if (!frame) throw std::runtime_error("Cannot write dedispersion frame metadata");
        std::cout << "Persistent zap list: " << generated_zap << " (" << zap_count << " channels)\n";
        std::ofstream mode(outdir + "/dedispersion_mode.json");
        mode << "{\"invDM\":" << (use_invDM ? "true" : "false")
             << ",\"rfi_preprocessing\":\"" << ((use_iqrm || zerodm || !zap_file.empty()) ? "gulp-main-v1" : "none") << "\""
             << ",\"zerodm_mode\":\"" << (zerodm ? "legacy" : "off") << "\""
             << ",\"iqrm_sigma\":" << iqrm_sigma << ",\"iqrm_radius\":" << effective_iqrm_radius
             << ",\"iqrm_edge\":" << (iqrm_edge ? "true" : "false")
             << ",\"rfi_gulp\":" << gulp_size << "}\n";
        mode.close();
        if (!mode) throw std::runtime_error("Cannot write dedispersion direction metadata");
        if (memory_cache) {
            try {
                memory_cache->finish();
                std::cout << "Native RFI cache complete: " << mem_cache_out << '\n';
            } catch (...) {
                ::unlink(datlist_out_path.c_str());
                ::unlink(inflist_out_path.c_str());
                throw;
            }
        }
    }

    if (!resident) {
        CUDA_CHECK(cudaFreeHost(h_raw[0]));
        CUDA_CHECK(cudaFreeHost(h_raw[1]));
    }
    CUDA_CHECK(cudaFreeHost(h_dedisp_out[0]));
    if (h_dedisp_out[1]) CUDA_CHECK(cudaFreeHost(h_dedisp_out[1]));
    CUDA_CHECK(cudaFree(d_stokes_i));
    CUDA_CHECK(cudaFree(d_transposed));
    CUDA_CHECK(cudaFree(d_dedisp_out));
    CUDA_CHECK(cudaFree(d_delay_table));
    CUDA_CHECK(cudaFree(d_dm_table));
    CUDA_CHECK(cudaStreamDestroy(stream));

    return close_error ? 1 : 0;
}

int main(int argc, char* argv[]) {
    try { return run_main(argc, argv); }
    catch (const std::exception& error) { std::cerr << "Error: " << error.what() << '\n'; return 1; }
}
