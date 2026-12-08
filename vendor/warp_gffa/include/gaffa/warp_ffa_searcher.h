#pragma once

#include "gaffa/cuda_memory.h"
#include "gaffa/ffa_cuda.h"
#include "gaffa/ffa_plan.h"
#include "gaffa/preprocessing_cuda.h"
#include "gaffa/warp_cuda.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace gaffa {

struct WarpFfaPeak {
  std::size_t series_index = 0;
  double accel = 0.0;
  double period = 0.0;
  double frequency = 0.0;
  std::size_t width = 0;
  double duty_cycle = 0.0;
  std::size_t width_index = 0;
  std::size_t period_index = 0;
  std::size_t phase = 0;
  std::size_t shift = 0;
  std::size_t bins = 0;
  float snr = 0.0F;
};

struct WarpFfaSearcherOptions {
  int device_id = 0;
  std::size_t nsamples = 0;
  double tsamp = 0.0;
  double period_min = 0.1;
  double period_max = 10.0;
  std::size_t bins_min = 256;
  std::size_t bins_max = 1024;
  std::size_t min_periods = 2;
  double duty_cycle_max = 0.20;
  double width_trial_spacing = 1.5;
  std::size_t series_tile_size = 16;
  bool enable_gpu_preprocess = true;
  double running_median_width_seconds = 5.0;
  bool enable_cuda_graphs = true;
};

class WarpFfaSearcher {
 public:
  explicit WarpFfaSearcher(const WarpFfaSearcherOptions& options);
  ~WarpFfaSearcher();

  WarpFfaSearcher(WarpFfaSearcher&&) noexcept;
  WarpFfaSearcher& operator=(WarpFfaSearcher&&) noexcept;
  WarpFfaSearcher(const WarpFfaSearcher&) = delete;
  WarpFfaSearcher& operator=(const WarpFfaSearcher&) = delete;

  void load_dm_batch(const float* host_batch,
                     std::size_t nseries,
                     bool preprocess_on_gpu = false);

  // Producer work precedes an event recorded on producer_stream (default stream
  // when omitted). Legacy callers must finish other producer streams first.
  // Copy into owned storage so the caller may release/reuse its input on return.
  void load_dm_batch_device(const float* device_batch,
                            std::size_t nseries,
                            bool preprocess_on_gpu = false);
  void load_dm_batch_device(const float* device_batch,
                            std::size_t nseries,
                            bool preprocess_on_gpu,
                            cudaStream_t producer_stream);

  std::vector<WarpFfaPeak> search_acceleration(double accel,
                                               float snr_threshold = 6.0F);

  [[nodiscard]] int device_id() const noexcept { return options_.device_id; }
  [[nodiscard]] std::size_t nsamples() const noexcept { return options_.nsamples; }
  [[nodiscard]] double tsamp() const noexcept { return options_.tsamp; }
  [[nodiscard]] std::size_t series_tile_size() const noexcept { return options_.series_tile_size; }
  [[nodiscard]] std::size_t current_nseries() const noexcept { return current_nseries_; }
  [[nodiscard]] const FfaSearchPlan& plan() const noexcept { return plan_; }

 private:
  void finish_loading_batch(std::size_t nseries, bool preprocess_on_gpu);
  WarpFfaSearcherOptions options_;
  std::size_t current_nseries_ = 0;

  FfaSearchPlan plan_;
  std::unique_ptr<CudaFfaProgram> program_;
  std::unique_ptr<CudaPreprocessProgram> preprocessor_;

  struct BatchInputEvent;
  std::unique_ptr<BatchInputEvent> batch_input_ready_;
  CudaDeviceBuffer<float> d_raw_batch_;
  CudaDeviceBuffer<float> d_warped_batch_;
  CudaDeviceBuffer<std::int32_t> d_warp_indices_;
  bool indexed_prepare_ = false;
  bool warp_indices_valid_ = false;
  double warp_indices_accel_ = 0.0;
};

}  // namespace gaffa
