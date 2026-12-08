#include "gaffa/warp_ffa_searcher.h"

#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>

namespace gaffa {
namespace {

void check_cuda(cudaError_t status, const char* msg) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(status));
  }
}

}  // namespace

struct WarpFfaSearcher::BatchInputEvent {
  explicit BatchInputEvent(int owner) : device(owner) {
    check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
               "WarpFfaSearcher create batch dependency event");
  }
  ~BatchInputEvent() {
    int previous = device;
    cudaGetDevice(&previous);
    cudaSetDevice(device);
    cudaEventDestroy(event);
    cudaSetDevice(previous);
  }
  int device;
  cudaEvent_t event = nullptr;
};

WarpFfaSearcher::WarpFfaSearcher(const WarpFfaSearcherOptions& options)
    : options_(options) {
  if (options_.nsamples == 0) {
    throw std::invalid_argument("WarpFfaSearcher: nsamples must be > 0");
  }
  if (options_.tsamp <= 0.0) {
    throw std::invalid_argument("WarpFfaSearcher: tsamp must be > 0");
  }
  if (options_.series_tile_size == 0) {
    throw std::invalid_argument("WarpFfaSearcher: series_tile_size must be > 0");
  }

  check_cuda(cudaSetDevice(options_.device_id), "WarpFfaSearcher cudaSetDevice");

  RiptideFfaPlanOptions plan_options{
      .period_min = options_.period_min,
      .period_max = options_.period_max,
      .bins_min = options_.bins_min,
      .bins_max = options_.bins_max,
      .min_periods = options_.min_periods,
      .duty_cycle_max = options_.duty_cycle_max,
      .width_trial_spacing = options_.width_trial_spacing,
  };
  plan_ = make_riptide_ffa_plan(options_.nsamples, options_.tsamp, plan_options);

  program_ = std::make_unique<CudaFfaProgram>(
      plan_,
      CudaFfaProgramOptions{.device_id = options_.device_id},
      [&] (std::size_t sts) {
        CudaFfaExecutionOptions opt{};
        opt.series_tile_size = sts;
        opt.enable_cuda_graphs = options_.enable_cuda_graphs;
        return opt;
      }(options_.series_tile_size));

  if (options_.enable_gpu_preprocess) {
    RiptidePreprocessOptions rpo{};
    rpo.running_median_width_seconds = options_.running_median_width_seconds;
    rpo.normalise = true;
    auto prep_plan = make_riptide_preprocess_plan(options_.tsamp, rpo);

    CudaPreprocessProgramOptions cppo{};
    cppo.device_id = options_.device_id;

    CudaPreprocessExecutionOptions cpeo{};
    cpeo.series_tile_size = options_.series_tile_size;
    cpeo.max_nsamples = options_.nsamples;
    cpeo.stream = program_->stream();

    preprocessor_ = std::make_unique<CudaPreprocessProgram>(prep_plan, cppo, cpeo);
  }

  const std::size_t batch_elements = options_.series_tile_size * options_.nsamples;
  d_raw_batch_ = CudaDeviceBuffer<float>(batch_elements);
  const char* prepare_mode = std::getenv("WARP_GFFA_PREPARE_MODE");
  const std::string mode = prepare_mode == nullptr ? "legacy" : prepare_mode;
  if (mode != "legacy" && mode != "indexed") {
    throw std::invalid_argument("WARP_GFFA_PREPARE_MODE must be legacy or indexed");
  }
  indexed_prepare_ = mode == "indexed" && options_.nsamples <=
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (indexed_prepare_) {
    d_warp_indices_ = CudaDeviceBuffer<std::int32_t>(options_.nsamples);
  }
  // Allocate the legacy warped temporary only when a nonzero acceleration
  // actually needs it. Identity searches prepare directly from the raw batch.
  batch_input_ready_ = std::make_unique<BatchInputEvent>(options_.device_id);
}

WarpFfaSearcher::~WarpFfaSearcher() = default;

WarpFfaSearcher::WarpFfaSearcher(WarpFfaSearcher&&) noexcept = default;
WarpFfaSearcher& WarpFfaSearcher::operator=(WarpFfaSearcher&&) noexcept = default;

void WarpFfaSearcher::load_dm_batch(const float* host_batch,
                                    std::size_t nseries,
                                    bool preprocess_on_gpu) {
  current_nseries_ = 0;
  if (host_batch == nullptr) {
    throw std::invalid_argument("WarpFfaSearcher: host_batch must not be null");
  }
  if (nseries == 0 || nseries > options_.series_tile_size) {
    throw std::invalid_argument(
        "WarpFfaSearcher: nseries (" + std::to_string(nseries) +
        ") must be between 1 and series_tile_size (" +
        std::to_string(options_.series_tile_size) + ")");
  }

  check_cuda(cudaSetDevice(options_.device_id), "load_dm_batch cudaSetDevice");

  const std::size_t elements = nseries * options_.nsamples;
  try {
    check_cuda(cudaMemcpyAsync(d_raw_batch_.data(), host_batch,
                          elements * sizeof(float), cudaMemcpyHostToDevice, program_->stream()),
               "load_dm_batch cudaMemcpy H2D");
    finish_loading_batch(nseries, preprocess_on_gpu);
  } catch (...) {
    cudaStreamSynchronize(program_->stream());
    throw;
  }
}

void WarpFfaSearcher::load_dm_batch_device(const float* device_batch,
                                           std::size_t nseries,
                                           bool preprocess_on_gpu) {
  load_dm_batch_device(device_batch, nseries, preprocess_on_gpu, nullptr);
}

void WarpFfaSearcher::load_dm_batch_device(const float* device_batch,
                                           std::size_t nseries,
                                           bool preprocess_on_gpu,
                                           cudaStream_t producer_stream) {
  current_nseries_ = 0;
  if (device_batch == nullptr) {
    throw std::invalid_argument("WarpFfaSearcher: device_batch must not be null");
  }
  if (nseries == 0 || nseries > options_.series_tile_size) {
    throw std::invalid_argument("WarpFfaSearcher: invalid device batch nseries");
  }
  check_cuda(cudaSetDevice(options_.device_id), "load_dm_batch_device cudaSetDevice");
  cudaPointerAttributes attributes{};
  check_cuda(cudaPointerGetAttributes(&attributes, device_batch),
             "load_dm_batch_device cudaPointerGetAttributes");
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != options_.device_id) {
    throw std::invalid_argument("WarpFfaSearcher: input must be device memory on the configured GPU");
  }
  check_cuda(cudaEventRecord(batch_input_ready_->event, producer_stream),
             "load_dm_batch_device record producer event");
  check_cuda(cudaStreamWaitEvent(program_->stream(), batch_input_ready_->event, 0),
             "load_dm_batch_device wait for producer");
  try {
    check_cuda(cudaMemcpyAsync(d_raw_batch_.data(), device_batch,
                          nseries * options_.nsamples * sizeof(float), cudaMemcpyDeviceToDevice,
                          program_->stream()), "load_dm_batch_device cudaMemcpyAsync D2D");
    finish_loading_batch(nseries, preprocess_on_gpu);
  } catch (...) {
    cudaStreamSynchronize(program_->stream());
    throw;
  }
}

void WarpFfaSearcher::finish_loading_batch(std::size_t nseries,
                                           bool preprocess_on_gpu) {

  if (preprocess_on_gpu) {
    if (!preprocessor_) {
      throw std::runtime_error("WarpFfaSearcher: GPU preprocessor not initialized");
    }
    MutableCudaTimeSeriesBatchView prep_view{};
    prep_view.data = d_raw_batch_.data();
    prep_view.nseries = nseries;
    prep_view.nsamples = options_.nsamples;
    prep_view.device_id = options_.device_id;
    preprocess_time_series_batch_inplace_cuda(*preprocessor_, prep_view);
    preprocessor_->synchronize();
  } else {
    check_cuda(cudaStreamSynchronize(program_->stream()), "load batch synchronize copy");
  }
  current_nseries_ = nseries;
}

std::vector<WarpFfaPeak> WarpFfaSearcher::search_acceleration(
    double accel,
    float snr_threshold) {
  if (current_nseries_ == 0) {
    throw std::runtime_error("WarpFfaSearcher: no DM batch currently loaded");
  }

  check_cuda(cudaSetDevice(options_.device_id), "search_acceleration cudaSetDevice");

  if (!std::isfinite(accel)) {
    throw std::invalid_argument("WarpFfaSearcher acceleration must be finite");
  }
  const bool identity_warp = std::abs(accel) < 1e-12;
  const bool indexed_warp = indexed_prepare_ && !identity_warp;
  if (indexed_warp) {
    if (!warp_indices_valid_ || warp_indices_accel_ != accel) {
      build_warp_index_map_cuda(d_warp_indices_.data(), options_.nsamples,
                               accel, options_.tsamp, program_->stream());
      warp_indices_accel_ = accel;
      warp_indices_valid_ = true;
    }
  } else if (!identity_warp) {
    if (d_warped_batch_.data() == nullptr) {
      d_warped_batch_ = CudaDeviceBuffer<float>(options_.series_tile_size * options_.nsamples);
    }
    warp_batch_quadratic_cuda(d_raw_batch_.data(), d_warped_batch_.data(),
                             options_.nsamples, accel, options_.tsamp,
                             current_nseries_, program_->stream());
  }
  CudaTimeSeriesBatchView search_view{};
  search_view.data = indexed_prepare_ || identity_warp ?
      d_raw_batch_.data() : d_warped_batch_.data();
  search_view.nseries = current_nseries_;
  search_view.nsamples = options_.nsamples;
  search_view.device_id = options_.device_id;

  FfaSearchOptions search_opts{};
  search_opts.snr_threshold = snr_threshold;

  FfaBatchSearchResult batch_result;
  if (indexed_warp) {
    const CudaSpan<const std::int32_t> indices{
        .data = d_warp_indices_.data(), .count = options_.nsamples,
        .device_id = options_.device_id};
    batch_result = run_ffa_batch_indexed_cuda(*program_, search_view, indices, search_opts);
  } else {
    batch_result = run_ffa_batch_cuda(*program_, search_view, search_opts);
  }

  std::vector<WarpFfaPeak> peaks;
  peaks.reserve(batch_result.peaks.size());
  for (const auto& bp : batch_result.peaks) {
    WarpFfaPeak wp{};
    wp.series_index = bp.series_index;
    wp.accel = accel;
    wp.period = bp.peak.period;
    wp.frequency = bp.peak.frequency;
    wp.width = bp.peak.width;
    wp.duty_cycle = bp.peak.duty_cycle;
    wp.width_index = bp.peak.width_index;
    wp.period_index = bp.peak.period_index;
    wp.phase = bp.peak.phase;
    wp.shift = bp.peak.shift;
    wp.bins = bp.peak.bins;
    wp.snr = bp.peak.snr;
    peaks.push_back(wp);
  }

  return peaks;
}

}  // namespace gaffa
