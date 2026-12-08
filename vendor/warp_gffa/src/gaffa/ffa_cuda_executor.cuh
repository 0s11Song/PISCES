// Public CUDA FFA objects and the stateful tile executor.
struct CudaFfaGroupGraph {
  cudaGraphExec_t graph_exec = nullptr;
  cudaGraph_t graph = nullptr;
  std::size_t captured_nseries = 0;
  float captured_snr_threshold = -1.0f;
  std::size_t captured_peak_capacity = 0;

  CudaFfaGroupGraph() = default;
  ~CudaFfaGroupGraph() { clear(); }

  CudaFfaGroupGraph(const CudaFfaGroupGraph&) = delete;
  CudaFfaGroupGraph& operator=(const CudaFfaGroupGraph&) = delete;

  CudaFfaGroupGraph(CudaFfaGroupGraph&& other) noexcept {
    move_from(std::move(other));
  }
  CudaFfaGroupGraph& operator=(CudaFfaGroupGraph&& other) noexcept {
    if (this != &other) {
      clear();
      move_from(std::move(other));
    }
    return *this;
  }

  void clear() {
    if (graph_exec) {
      cudaGraphExecDestroy(graph_exec);
      graph_exec = nullptr;
    }
    if (graph) {
      cudaGraphDestroy(graph);
      graph = nullptr;
    }
    captured_nseries = 0;
    captured_snr_threshold = -1.0f;
    captured_peak_capacity = 0;
  }

 private:
  void move_from(CudaFfaGroupGraph&& other) noexcept {
    graph_exec = other.graph_exec;
    graph = other.graph;
    captured_nseries = other.captured_nseries;
    captured_snr_threshold = other.captured_snr_threshold;
    captured_peak_capacity = other.captured_peak_capacity;

    other.graph_exec = nullptr;
    other.graph = nullptr;
    other.captured_nseries = 0;
    other.captured_snr_threshold = -1.0f;
    other.captured_peak_capacity = 0;
  }
};

struct CudaFfaProgramImpl {
  explicit CudaFfaProgramImpl(CudaFfaExecutionPlan execution_plan,
                              CudaFfaExecutionOptions execution_options,
                              const CudaFfaProgramOptions& program_options)
      : device_id(program_options.device_id),
        execution_plan(std::move(execution_plan)),
        execution_options(std::move(execution_options)) {
    validate_program_options(program_options);
    validate_execution_options(this->execution_options);
    check_cuda(cudaSetDevice(device_id), "CUDA FFA select device before stream creation");
    if (this->execution_options.stream == nullptr) {
      check_cuda(cudaStreamCreateWithFlags(&owned_stream, cudaStreamNonBlocking),
                 "CUDA FFA create owned stream");
      const auto status = cudaEventCreateWithFlags(&default_input_ready, cudaEventDisableTiming);
      if (status != cudaSuccess) {
        cudaStreamDestroy(owned_stream);
        owned_stream = nullptr;
        check_cuda(status, "CUDA FFA create input dependency event");
      }
      this->execution_options.stream = owned_stream;
    }
  }

  ~CudaFfaProgramImpl() {
    int previous_device = device_id;
    cudaGetDevice(&previous_device);
    cudaSetDevice(device_id);
    if (owned_stream != nullptr) cudaStreamSynchronize(owned_stream);
    group_graphs.clear();
    if (default_input_ready != nullptr) cudaEventDestroy(default_input_ready);
    if (owned_stream != nullptr) {
      cudaStreamDestroy(owned_stream);
      owned_stream = nullptr;
    }
    cudaSetDevice(previous_device);
  }

  cudaStream_t owned_stream = nullptr;
  cudaEvent_t default_input_ready = nullptr;

  int device_id = 0;
  CudaFfaExecutionPlan execution_plan;
  CudaFfaExecutionOptions execution_options;
  FfaCudaProgramLayout layout;
  FfaCudaProgramOps ops;
  std::unique_ptr<CudaFfaWorkspace> workspace;
  std::vector<CudaFfaGroupGraph> group_graphs;
  std::vector<FfaCudaPeak> host_compact_peaks;
  std::size_t previous_peak_count = 0;
};

CudaFfaExecutionPlan::CudaFfaExecutionPlan(
    std::vector<CudaFfaPrepareGroup> groups,
    std::size_t max_prepared_nsamples,
    std::size_t max_transform_elements,
    std::size_t max_detection_slots_per_series)
    : groups_(std::move(groups)),
      max_prepared_nsamples_(max_prepared_nsamples),
      max_transform_elements_(max_transform_elements),
      max_detection_slots_per_series_(max_detection_slots_per_series) {}

std::span<const CudaFfaPrepareGroup> CudaFfaExecutionPlan::groups() const
    noexcept {
  return groups_;
}

std::size_t CudaFfaExecutionPlan::max_prepared_nsamples() const noexcept {
  return max_prepared_nsamples_;
}

std::size_t CudaFfaExecutionPlan::max_transform_elements() const noexcept {
  return max_transform_elements_;
}

std::size_t CudaFfaExecutionPlan::max_detection_slots_per_series() const
    noexcept {
  return max_detection_slots_per_series_;
}

CudaFfaProgram::CudaFfaProgram(
    CudaFfaExecutionPlan execution_plan,
    const CudaFfaProgramOptions& program_options,
    const CudaFfaExecutionOptions& execution_options)
    : impl_(std::make_unique<CudaFfaProgramImpl>(
          std::move(execution_plan), execution_options, program_options)) {
  validate_program_options(program_options);
  validate_execution_options(execution_options);
  check_cuda(cudaSetDevice(program_options.device_id), "cudaSetDevice");
  impl_->device_id = program_options.device_id;
  FfaCudaProgramBuildState build_state;
  build_state.layout.groups.reserve(impl_->execution_plan.groups().size());

  for (const auto& group : impl_->execution_plan.groups()) {
    FfaCudaProgramGroup program_group;
    program_group.tasks.reserve(group.tasks.size());
    for (const auto& task : group.tasks) {
      append_program_task_layout(task, build_state, program_group,
                                 impl_->device_id);
    }
    build_state.layout.groups.push_back(std::move(program_group));
  }
  configure_subtree_dynamic_shared_memory(
      build_state.max_subtree_shared_bytes);
  impl_->ops = materialize_program_ops(build_state);
  impl_->layout = std::move(build_state.layout);
  impl_->workspace = std::make_unique<CudaFfaWorkspace>(
      impl_->execution_plan, impl_->execution_options, impl_->device_id);
  impl_->group_graphs.resize(impl_->execution_plan.groups().size());
}

CudaFfaProgram::CudaFfaProgram(
    const FfaSearchPlan& plan,
    const CudaFfaProgramOptions& program_options,
    const CudaFfaExecutionOptions& execution_options)
    : CudaFfaProgram(make_ffa_cuda_execution_plan(plan), program_options,
                     execution_options) {
}

CudaFfaProgram::~CudaFfaProgram() = default;

CudaFfaProgram::CudaFfaProgram(CudaFfaProgram&&) noexcept = default;

CudaFfaProgram& CudaFfaProgram::operator=(CudaFfaProgram&&) noexcept = default;

bool CudaFfaProgram::empty() const noexcept {
  return impl_ == nullptr;
}

const CudaFfaExecutionPlan& CudaFfaProgram::execution_plan() const {
  if (empty()) {
    throw std::logic_error("CUDA FFA program must not be empty");
  }
  return impl_->execution_plan;
}

int CudaFfaProgram::device_id() const {
  if (empty()) {
    throw std::logic_error("CUDA FFA program must not be empty");
  }
  return impl_->device_id;
}

cudaStream_t CudaFfaProgram::stream() const {
  if (empty()) throw std::logic_error("CUDA FFA program must not be empty");
  return impl_->execution_options.stream;
}

std::size_t CudaFfaProgram::tile_capacity() const {
  if (empty()) {
    throw std::logic_error("CUDA FFA program must not be empty");
  }
  return impl_->execution_options.series_tile_size;
}

const CudaFfaWorkspaceShape& CudaFfaProgram::workspace_shape() const {
  if (empty()) {
    throw std::logic_error("CUDA FFA program must not be empty");
  }
  return impl_->workspace->shape;
}

std::size_t CudaFfaProgram::device_metadata_bytes() const {
  if (empty()) {
    throw std::logic_error("CUDA FFA program must not be empty");
  }
  return checked_add(
      checked_add(
          checked_add(impl_->ops.subtree_ops.bytes(),
                      impl_->ops.subtree_schedules.bytes(),
                      "CUDA FFA program metadata byte size overflow"),
          checked_add(
              checked_add(impl_->ops.subtree_levels.bytes(),
                          impl_->ops.subtree_copy_ops.bytes(),
                          "CUDA FFA program metadata byte size overflow"),
              impl_->ops.subtree_merge_ops.bytes(),
              "CUDA FFA program metadata byte size overflow"),
          "CUDA FFA program metadata byte size overflow"),
      checked_add(
          checked_add(impl_->ops.copy_ops.bytes(), impl_->ops.merge_ops.bytes(),
                      "CUDA FFA program metadata byte size overflow"),
          impl_->ops.detection_trials.bytes(),
          "CUDA FFA program metadata byte size overflow"),
      "CUDA FFA program metadata byte size overflow");
}

CudaFfaExecutionPlan make_ffa_cuda_execution_plan(const FfaSearchPlan& plan) {
  validate_plan_for_workspace(plan);

  const std::size_t input_nsamples = plan.tasks.front().input_nsamples;
  std::vector<CudaFfaPrepareGroup> groups;
  std::size_t max_prepared_nsamples = 0;
  std::size_t max_transform_elements = 0;
  std::size_t max_detection_slots_per_series = 0;
  for (const auto& task : plan.tasks) {
    if (task.input_nsamples != input_nsamples) {
      throw std::invalid_argument(
          "CUDA FFA plan tasks must share input_nsamples");
    }
    const std::size_t transform_elements = checked_multiply(
        task.rows, task.bins, "CUDA FFA task layout size overflow");
    const FfaDetectionPlan detection_plan =
        make_ffa_detection_plan(plan.width_trials, task.bins);
    const std::size_t detection_slots_per_series = checked_multiply(
        task.rows_eval, detection_plan.boxcar_trials.size(),
        "CUDA FFA detection slot count overflow");
    const CudaFfaTaskLayout task_layout{
        .task = task,
        .shape = FfaTransformShape{
            .rows = task.rows,
            .bins = task.bins,
        },
        .detection_plan = detection_plan,
        .transform_elements = transform_elements,
        .detection_slots_per_series = detection_slots_per_series,
    };

    auto group = std::find_if(
        groups.begin(), groups.end(),
        [&](const CudaFfaPrepareGroup& candidate) {
          return candidate.prepare_key.input_nsamples == task.input_nsamples &&
                 candidate.prepare_key.downsample_factor ==
                     task.downsample_factor;
        });
    if (group == groups.end()) {
      group = groups.insert(
          groups.end(),
          CudaFfaPrepareGroup{
              .prepare_key = CudaFfaPrepareKey{
                  .input_nsamples = task.input_nsamples,
                  .downsample_factor = task.downsample_factor,
              },
              .prepared_nsamples = task.prepared_nsamples,
          });
    }

    if (group->prepared_nsamples != task.prepared_nsamples) {
      throw std::logic_error(
          "CUDA FFA prepare group has inconsistent prepared_nsamples");
    }
    group->tasks.push_back(task_layout);
    max_prepared_nsamples =
        std::max(max_prepared_nsamples, task.prepared_nsamples);
    max_transform_elements =
        std::max(max_transform_elements, transform_elements);
    max_detection_slots_per_series = std::max(
        max_detection_slots_per_series, detection_slots_per_series);
  }

  return CudaFfaExecutionPlan(std::move(groups), max_prepared_nsamples,
                              max_transform_elements,
                              max_detection_slots_per_series);
}

CudaFfaWorkspaceShape estimate_ffa_cuda_workspace(
    const CudaFfaExecutionPlan& plan,
    const CudaFfaExecutionOptions& options) {
  validate_execution_options(options);
  if (plan.groups().empty()) {
    throw std::invalid_argument(
        "CUDA FFA execution plan must contain at least one group");
  }
  if (plan.max_prepared_nsamples() == 0) {
    throw std::invalid_argument(
        "CUDA FFA execution plan max_prepared_nsamples must be > 0");
  }
  if (plan.max_transform_elements() == 0) {
    throw std::invalid_argument(
        "CUDA FFA execution plan max_task_elements must be > 0");
  }
  if (plan.max_detection_slots_per_series() == 0) {
    throw std::invalid_argument(
        "CUDA FFA execution plan max_detection_slots_per_series must be > 0");
  }

  const std::size_t prepared_count = checked_multiply(
      options.series_tile_size, plan.max_prepared_nsamples(),
      "CUDA FFA prepared workspace element count overflow");
  const std::size_t task_count = checked_multiply(
      options.series_tile_size, plan.max_transform_elements(),
      "CUDA FFA transform workspace element count overflow");
  const std::size_t detection_count = checked_multiply(
      options.series_tile_size, plan.max_detection_slots_per_series(),
      "CUDA FFA detection workspace element count overflow");
  const std::size_t full_peak_bytes = checked_multiply(
      detection_count, sizeof(FfaCudaPeak),
      "CUDA FFA detection peak workspace byte size overflow");

  CudaFfaWorkspaceShape shape{
      .series_tile_size = options.series_tile_size,
      .max_prepared_nsamples = plan.max_prepared_nsamples(),
      .max_task_elements = plan.max_transform_elements(),
      .max_detection_slots_per_series =
          plan.max_detection_slots_per_series(),
      .prepared_bytes = checked_float_bytes(
          prepared_count, "CUDA FFA prepared workspace byte size overflow"),
      .scratch_bytes = checked_float_bytes(
          task_count, "CUDA FFA scratch workspace byte size overflow"),
      .output_bytes = checked_float_bytes(
          task_count, "CUDA FFA output workspace byte size overflow"),
      .detection_compact_bytes =
          std::min(full_peak_bytes, options.initial_peak_buffer_bytes),
  };
  shape.total_bytes = checked_add(
      checked_add(
          checked_add(shape.prepared_bytes, shape.scratch_bytes,
                      "CUDA FFA workspace byte size overflow"),
          shape.output_bytes, "CUDA FFA workspace byte size overflow"),
      shape.detection_compact_bytes,
      "CUDA FFA workspace byte size overflow");

  if (options.workspace_bytes_limit != 0 &&
      shape.total_bytes > options.workspace_bytes_limit) {
    throw std::runtime_error("CUDA FFA workspace exceeds workspace_bytes_limit");
  }

  return shape;
}

void prepare_ffa_input_cuda(CudaTimeSeriesBatchView input,
                            const FfaSearchTask& task,
                            CudaSpan<float> output,
                            const CudaLaunchOptions& options) {
  validate_prepare_arguments(input, task, output, options);
  check_cuda(cudaSetDevice(options.device_id), "cudaSetDevice");

  const auto threads = static_cast<unsigned int>(options.threads_per_block);
  const std::size_t x_blocks =
      (task.prepared_nsamples + threads - 1) / threads;
  const dim3 block(threads);
  const dim3 grid(
      checked_grid_dim(x_blocks, "CUDA FFA prepare grid x overflow"),
      checked_grid_dim(input.nseries, "CUDA FFA prepare grid y overflow"));

  if (task.downsample_factor == 1.0) {
    prepare_copy_float_kernel<<<grid, block, 0, options.stream>>>(
        input.data, input.nsamples, output.data, task.prepared_nsamples);
    check_cuda(cudaGetLastError(), "prepare_ffa_input_cuda kernel launch");
    if (options.synchronize_after_call) {
      check_cuda(cudaStreamSynchronize(options.stream),
                 "prepare_ffa_input_cuda synchronize");
    }
  } else {
    downsample_weighted_sum_cuda(input, task.downsample_factor, output,
                                 options);
    return;
  }
}

void prepare_ffa_input_indexed_cuda(
    CudaTimeSeriesBatchView input,
    CudaSpan<const std::int32_t> indices,
    const FfaSearchTask& task,
    CudaSpan<float> output,
    const CudaLaunchOptions& options) {
  validate_prepare_arguments(input, task, output, options);
  downsample_weighted_sum_indexed_cuda(input, indices, task.downsample_factor,
                                      output, options);
}

void ffa_transform_block_cuda(CudaFfaInput input,
                              CudaFfaBuffer scratch,
                              CudaFfaBuffer output,
                              const CudaLaunchOptions& options) {
  (void)validate_transform_arguments(input, scratch, output, options);
  if (!options.synchronize_after_call) {
    throw std::invalid_argument(
        "CUDA FFA materialized transform requires synchronize_after_call=true");
  }
  check_cuda(cudaSetDevice(options.device_id), "cudaSetDevice");

  const std::vector<FfaCudaTransformLevel> levels =
      build_transform_levels(input.shape);
  const std::vector<FfaCudaDeviceTransformLevel> device_levels =
      materialize_device_levels(levels, input.shape);
  launch_transform_levels(levels, device_levels, input, scratch, output,
                          options);
}

void ffa_transform_block_cuda(const CudaFfaProgram& program,
                              std::size_t group_index,
                              std::size_t task_index,
                              CudaFfaInput input,
                              CudaFfaBuffer scratch,
                              CudaFfaBuffer output,
                              const CudaLaunchOptions& options) {
  if (program.empty()) {
    throw std::invalid_argument("CUDA FFA program must not be empty");
  }
  validate_launch_options(options);
  if (program.device_id() != options.device_id) {
    throw std::invalid_argument(
        "CUDA FFA program device_id must match launch device_id");
  }
  if (group_index >= program.impl_->layout.groups.size()) {
    throw std::out_of_range("CUDA FFA program group_index is out of range");
  }
  const auto& group = program.impl_->layout.groups[group_index];
  const auto& plan_group = program.impl_->execution_plan.groups()[group_index];
  if (task_index >= group.tasks.size()) {
    throw std::out_of_range("CUDA FFA program task_index is out of range");
  }

  const auto& program_task = group.tasks[task_index];
  const auto& task_layout = plan_group.tasks[task_index];
  (void)validate_transform_arguments(input, scratch, output, options);
  validate_transform_matches_task(input, scratch, output, task_layout);
  if (program_task.level_count == 0) {
    throw std::logic_error("CUDA FFA program task has no transform levels");
  }

  check_cuda(cudaSetDevice(options.device_id), "cudaSetDevice");
  launch_program_transform(program_task, program.impl_->layout,
                           program.impl_->ops, input, scratch, output,
                           options);
}

namespace detail {

// Always end capture, including when a checked kernel launch throws. Captured
// work is never considered executed until instantiation and launch succeed.
class CudaFfaStreamCapture {
 public:
  explicit CudaFfaStreamCapture(cudaStream_t stream) : stream_(stream) {
    check_cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal),
               "CUDA FFA begin graph capture");
  }
  CudaFfaStreamCapture(const CudaFfaStreamCapture&) = delete;
  CudaFfaStreamCapture& operator=(const CudaFfaStreamCapture&) = delete;
  ~CudaFfaStreamCapture() {
    if (active_) {
      cudaGraph_t abandoned = nullptr;
      cudaStreamEndCapture(stream_, &abandoned);
      if (abandoned != nullptr) cudaGraphDestroy(abandoned);
    }
  }
  void finish(cudaGraph_t* graph) {
    active_ = false;
    check_cuda(cudaStreamEndCapture(stream_, graph), "CUDA FFA end graph capture");
  }
 private:
  cudaStream_t stream_;
  bool active_ = true;
};

// Executes one dense [series][sample] tile using workspace owned by a
// long-lived CudaFfaProgram. It intentionally owns no CUDA allocations.
class CudaFfaTileRunner {
 private:
  static CudaFfaWorkspace& workspace_for(CudaFfaProgram& program) {
    if (program.empty() || program.impl_->workspace == nullptr) {
      throw std::invalid_argument("CUDA FFA program must not be empty");
    }
    return *program.impl_->workspace;
  }

 public:
  CudaFfaTileRunner(CudaFfaProgram& program, FfaSearchOptions search_options,
                    CudaSpan<const std::int32_t> indices = {})
      : program_(program), search_options_(search_options),
        workspace_(workspace_for(program)), indices_(indices) {
    validate_search_options(search_options_);
    check_cuda(cudaSetDevice(program_.device_id()), "cudaSetDevice");
  }

  FfaBatchSearchResult run_tile(CudaTimeSeriesBatchView input) {
    validate_tile(input);
    if (program_.impl_->default_input_ready != nullptr) {
      // Preserve the old null-stream input ordering. Producers on another
      // nonblocking stream must use stream() or finish before this call.
      check_cuda(cudaEventRecord(program_.impl_->default_input_ready, nullptr),
                 "CUDA FFA record default-stream input dependency");
      check_cuda(cudaStreamWaitEvent(program_.stream(),
                                    program_.impl_->default_input_ready, 0),
                 "CUDA FFA wait for default-stream input");
    }
    FfaBatchSearchResult result;
    result.peaks.reserve(program_.impl_->previous_peak_count);
    std::vector<std::size_t> peak_counts(input.nseries, 0);
    const CudaLaunchOptions launch =
        program_.impl_->execution_options.async_launch_options(
            program_.device_id());
    const auto groups = program_.execution_plan().groups();
    for (std::size_t group_index = 0; group_index < groups.size();
         ++group_index) {
      for (;;) {
        const CudaFfaGroupPeakSummary summary =
            execute_prepare_group(group_index, input, launch);
        if (!summary.overflow) {
          collect_group_peaks(group_index, input.nseries, summary.count,
                              peak_counts, result);
          break;
        }
        grow_peak_buffer(group_index, summary.count);
      }
    }
    std::sort(result.peaks.begin(), result.peaks.end(),
              [](const FfaBatchPeak& lhs, const FfaBatchPeak& rhs) {
                if (lhs.series_index != rhs.series_index) {
                  return lhs.series_index < rhs.series_index;
                }
                return is_better_ffa_peak(lhs.peak, rhs.peak);
              });
    program_.impl_->previous_peak_count = result.peaks.size();
    return result;
  }

 private:
  struct CudaFfaGroupPeakSummary {
    std::size_t count = 0;
    bool overflow = false;
  };

  void reset_group_peak_buffer() {
    check_cuda(cudaMemsetAsync(workspace_.detection_peak_count.data(), 0,
                               sizeof(unsigned long long),
                               program_.impl_->execution_options.stream),
               "CUDA FFA peak count reset");
    check_cuda(cudaMemsetAsync(workspace_.detection_peak_overflow.data(), 0,
                               sizeof(unsigned int),
                               program_.impl_->execution_options.stream),
               "CUDA FFA peak overflow reset");
  }

  CudaFfaGroupPeakSummary execute_prepare_group(
      std::size_t group_index,
      CudaTimeSeriesBatchView input,
      const CudaLaunchOptions& launch) {
    const auto& group = program_.execution_plan().groups()[group_index];
    reset_group_peak_buffer();

    const auto prepared = workspace_.prepared_span(
        input.nseries, group.prepared_nsamples, program_.device_id());
    if (indices_.data != nullptr) {
      prepare_ffa_input_indexed_cuda(input, indices_, group.tasks.front().task, prepared, launch);
    } else {
      prepare_ffa_input_cuda(input, group.tasks.front().task, prepared, launch);
    }

    auto& graph_cache = program_.impl_->group_graphs[group_index];
    const auto& execution = program_.impl_->execution_options;
    const bool use_graph = execution.enable_cuda_graphs &&
                           execution.stream != cudaStreamLegacy;
    const bool cache_matches = graph_cache.graph_exec != nullptr &&
        graph_cache.captured_nseries == input.nseries &&
        graph_cache.captured_snr_threshold == search_options_.snr_threshold &&
        graph_cache.captured_peak_capacity == workspace_.peak_capacity_records();

    if (!use_graph) {
      enqueue_group_tasks(group_index, input.nseries, launch);
    } else {
      if (!cache_matches) {
        graph_cache.clear();
        try {
          CudaFfaStreamCapture capture(execution.stream);
          enqueue_group_tasks(group_index, input.nseries, launch);
          capture.finish(&graph_cache.graph);
          check_cuda(cudaGraphInstantiate(&graph_cache.graph_exec,
                                           graph_cache.graph, nullptr, nullptr, 0),
                     "CUDA FFA instantiate graph");
          graph_cache.captured_nseries = input.nseries;
          graph_cache.captured_snr_threshold = search_options_.snr_threshold;
          graph_cache.captured_peak_capacity = workspace_.peak_capacity_records();
        } catch (...) {
          graph_cache.clear();
          throw;
        }
      }
      check_cuda(cudaGraphLaunch(graph_cache.graph_exec, execution.stream),
                 "CUDA FFA graph launch");
    }

    check_cuda(cudaStreamSynchronize(program_.impl_->execution_options.stream),
               "CUDA FFA group synchronize");
    unsigned long long count = 0;
    unsigned int overflow = 0;
    check_cuda(cudaMemcpy(&count, workspace_.detection_peak_count.data(),
                          sizeof(count), cudaMemcpyDeviceToHost),
               "CUDA FFA peak count D2H");
    check_cuda(cudaMemcpy(&overflow, workspace_.detection_peak_overflow.data(),
                          sizeof(overflow), cudaMemcpyDeviceToHost),
               "CUDA FFA peak overflow D2H");
    if (count > std::numeric_limits<std::size_t>::max()) {
      throw std::overflow_error("CUDA FFA peak count exceeds host size_t");
    }
    return CudaFfaGroupPeakSummary{
        .count = static_cast<std::size_t>(count),
        .overflow = overflow != 0 || count > workspace_.peak_capacity_records(),
    };
  }

  void enqueue_group_tasks(std::size_t group_index, std::size_t nseries,
                           const CudaLaunchOptions& launch) {
    const auto& group = program_.execution_plan().groups()[group_index];
    for (std::size_t task_index = 0; task_index < group.tasks.size();
         ++task_index) {
      const auto& task = group.tasks[task_index];
      const CudaFfaInput prepared_input = workspace_.prepared_input(
          nseries, group, task, program_.device_id());
      CudaFfaBuffer scratch = workspace_.transform_buffer(
          workspace_.scratch, nseries, task, program_.device_id());
      CudaFfaBuffer output = workspace_.transform_buffer(
          workspace_.output, nseries, task, program_.device_id());
      const auto& program_task =
          program_.impl_->layout.groups[group_index].tasks[task_index];

      const bool fuse_terminal =
          can_fuse_terminal_merge(program_task, program_.impl_->layout);
      if (fuse_terminal) {
        launch_program_transform_before_terminal(
            program_task, program_.impl_->layout, program_.impl_->ops,
            prepared_input, scratch, output, launch);
      } else {
        launch_program_transform(
            program_task, program_.impl_->layout, program_.impl_->ops,
            prepared_input, scratch, output, launch);
      }
      enqueue_task_detection(group_index, task_index, nseries,
                             prepared_input, scratch, output, fuse_terminal);
    }
  }

  void grow_peak_buffer(std::size_t group_index, std::size_t required_records) {
    const auto& options = program_.impl_->execution_options;
    const auto& group = program_.execution_plan().groups()[group_index];
    std::size_t group_detection_slots = 0;
    for (const auto& task_layout : group.tasks) {
      group_detection_slots = checked_add(
          group_detection_slots, task_layout.detection_slots_per_series,
          "CUDA FFA group detection slot overflow");
    }
    const std::size_t plan_records = checked_multiply(
        workspace_.shape.series_tile_size,
        group_detection_slots,
        "CUDA FFA peak record count overflow");
    const std::size_t max_records = std::min(
        plan_records, options.max_peak_buffer_bytes / sizeof(FfaCudaPeak));
    const std::size_t current_records = workspace_.peak_capacity_records();
    if (required_records > max_records) {
      throw std::runtime_error(
          "CUDA FFA compact peak buffer exceeded max_peak_buffer_bytes: "
          "group_index=" + std::to_string(group_index) +
          " observed_peak_records=" + std::to_string(required_records) +
          " required_bytes=" +
          std::to_string(checked_multiply(required_records,
                                          sizeof(FfaCudaPeak),
                                          "CUDA FFA peak byte size overflow")) +
          " max_peak_buffer_bytes=" +
          std::to_string(options.max_peak_buffer_bytes));
    }
    const std::size_t doubled_records = checked_multiply(
        current_records, 2, "CUDA FFA peak buffer capacity overflow");
    const std::size_t next_records =
        std::min(max_records, std::max(doubled_records, required_records));
    if (next_records <= current_records) {
      throw std::logic_error("CUDA FFA peak buffer growth made no progress");
    }
    const std::size_t next_bytes = checked_multiply(
        next_records, sizeof(FfaCudaPeak),
        "CUDA FFA peak buffer byte size overflow");
    if (options.workspace_bytes_limit != 0 &&
        checked_add(workspace_.shape.total_bytes -
                        workspace_.shape.detection_compact_bytes,
                    next_bytes, "CUDA FFA workspace byte size overflow") >
            options.workspace_bytes_limit) {
      throw std::runtime_error(
          "CUDA FFA compact peak buffer growth exceeds workspace_bytes_limit");
    }
    workspace_.resize_peak_buffer(next_records);
    for (auto& g : program_.impl_->group_graphs) {
      g.clear();
    }
  }

  void enqueue_task_detection(std::size_t group_index,
                              std::size_t task_index,
                              std::size_t nseries,
                              CudaFfaInput input,
                              CudaFfaBuffer scratch,
                              CudaFfaBuffer transform,
                              bool fuse_terminal) {
    const auto& program_group = program_.impl_->layout.groups[group_index];
    const auto& program_task = program_group.tasks[task_index];
    const auto& task =
        program_.impl_->execution_plan.groups()[group_index].tasks[task_index];
    if (task_index > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("CUDA FFA task index overflow");
    }
    if (program_task.detection_trial_count !=
        task.detection_plan.boxcar_trials.size()) {
      throw std::logic_error("CUDA FFA detection metadata mismatch");
    }
    const std::size_t profile_and_prefix_elements =
        fuse_terminal
            ? checked_add(
                  task.shape.bins,
                  checked_add(task.shape.bins,
                              task.detection_plan.max_width + 1,
                              "CUDA FFA terminal detection shared size overflow"),
                  "CUDA FFA terminal detection shared size overflow")
            : task.shape.bins + task.detection_plan.max_width + 1;
    const std::size_t shared_bytes = checked_float_bytes(
        profile_and_prefix_elements,
        "CUDA FFA detection shared-memory size overflow");
    const dim3 grid(
        checked_grid_dim(task.task.rows_eval,
                         "CUDA FFA detection grid x overflow"),
        checked_grid_dim(nseries, "CUDA FFA detection grid y overflow"));
    if (fuse_terminal) {
      const FfaCudaProgramLevel& terminal = program_.impl_->layout.levels[
          program_task.level_begin + program_task.level_count - 1];
      detect_ffa_terminal_merge_kernel<<<
          grid, kFfaDetectionThreads, shared_bytes,
          program_.impl_->execution_options.stream>>>(
          input.data, scratch.data, transform.data, input.stride,
          scratch.stride, transform.stride, task.task.rows_eval,
          task.shape.bins,
          program_.impl_->ops.merge_ops.data() + terminal.merge_offset,
          program_.impl_->ops.detection_trials.data() +
              program_task.detection_trial_offset,
          program_task.detection_trial_count, task.detection_plan.max_width,
          ffa_task_stdnoise(task.task), search_options_.snr_threshold,
          static_cast<std::uint32_t>(task_index),
          workspace_.detection_compact.data(),
          workspace_.detection_compact.size(),
          workspace_.detection_peak_count.data(),
          workspace_.detection_peak_overflow.data());
    } else {
      detect_ffa_rows_kernel<<<grid, kFfaDetectionThreads, shared_bytes,
                               program_.impl_->execution_options.stream>>>(
          transform.data, transform.stride, task.task.rows_eval, task.shape.bins,
          program_.impl_->ops.detection_trials.data() +
              program_task.detection_trial_offset,
          program_task.detection_trial_count, task.detection_plan.max_width,
          ffa_task_stdnoise(task.task), search_options_.snr_threshold,
          static_cast<std::uint32_t>(task_index),
          workspace_.detection_compact.data(),
          workspace_.detection_compact.size(),
          workspace_.detection_peak_count.data(),
          workspace_.detection_peak_overflow.data());
    }
    check_cuda(cudaGetLastError(), "CUDA FFA detection kernel launch");
  }

  void collect_group_peaks(std::size_t group_index,
                           std::size_t nseries,
                           std::size_t selected_count,
                           std::vector<std::size_t>& peak_counts,
                           FfaBatchSearchResult& result) {
    auto& compact_peaks = program_.impl_->host_compact_peaks;
    compact_peaks.resize(selected_count);
    if (!compact_peaks.empty()) {
      check_cuda(cudaMemcpy(compact_peaks.data(),
                            workspace_.detection_compact.data(),
                            compact_peaks.size() * sizeof(FfaCudaPeak),
                            cudaMemcpyDeviceToHost),
                 "CUDA FFA detection compact peaks D2H");
    }
    for (const FfaCudaPeak& compact_peak : compact_peaks) {
      const auto& group = program_.impl_->execution_plan.groups()[group_index];
      if (compact_peak.task_index >= group.tasks.size()) {
        throw std::logic_error("CUDA FFA peak task index is invalid");
      }
      const auto& task = group.tasks[compact_peak.task_index];
      if (compact_peak.series_index >= nseries ||
          compact_peak.shift >= task.task.rows_eval ||
          compact_peak.width_index >= task.detection_plan.boxcar_trials.size() ||
          !std::isfinite(compact_peak.snr)) {
        throw std::logic_error("CUDA FFA detection peak metadata is invalid");
      }
      std::size_t& count = peak_counts[compact_peak.series_index];
      if (search_options_.max_peaks != 0 && count >= search_options_.max_peaks) {
        throw std::runtime_error(
            "CUDA FFA detection peak count exceeded max_peaks safety guard");
      }
      const FfaBoxcarTrial& trial = task.detection_plan.boxcar_trials[
          compact_peak.width_index];
      result.peaks.push_back(FfaBatchPeak{
          .series_index = compact_peak.series_index,
          .peak = make_ffa_peak(task.task, trial, compact_peak.shift,
                                compact_peak.phase, compact_peak.snr),
      });
      ++count;
    }
  }

  void validate_tile(CudaTimeSeriesBatchView input) const {
    if (input.data == nullptr) {
      throw std::invalid_argument("CUDA FFA executor input data must not be null");
    }
    if (input.nseries == 0 || input.nseries > program_.tile_capacity()) {
      throw std::invalid_argument(
          "CUDA FFA tile nseries must be within program tile_capacity");
    }
    if (input.device_id != program_.device_id()) {
      throw std::invalid_argument(
          "CUDA FFA executor input device_id must match program device_id");
    }
    for (const auto& group : program_.execution_plan().groups()) {
      if (group.prepare_key.input_nsamples != input.nsamples) {
        throw std::invalid_argument(
            "CUDA FFA executor tile nsamples must match execution plan");
      }
    }
  }

  CudaFfaProgram& program_;
  FfaSearchOptions search_options_;
  CudaFfaWorkspace& workspace_;
  CudaSpan<const std::int32_t> indices_;
};

}  // namespace detail

FfaBatchSearchResult run_ffa_batch_cuda(
    CudaFfaProgram& program,
    CudaTimeSeriesBatchView batch,
    const FfaSearchOptions& options) {
  detail::CudaFfaTileRunner runner(program, options);
  return runner.run_tile(batch);
}

FfaBatchSearchResult run_ffa_batch_indexed_cuda(
    CudaFfaProgram& program,
    CudaTimeSeriesBatchView batch,
    CudaSpan<const std::int32_t> indices,
    const FfaSearchOptions& options) {
  if (indices.data == nullptr || indices.count != batch.nsamples ||
      indices.device_id != batch.device_id) {
    throw std::invalid_argument("CUDA FFA indexed map must match the input time axis and device");
  }
  detail::CudaFfaTileRunner runner(program, options, indices);
  return runner.run_tile(batch);
}

FfaSearchResult search_ffa_cuda(CudaFfaProgram& program,
                                 CudaSpan<const float> time_series,
                                 const FfaSearchOptions& options) {
  if (time_series.data == nullptr || time_series.count == 0) {
    throw std::invalid_argument("CUDA FFA time series must not be empty");
  }
  if (time_series.device_id != program.device_id()) {
    throw std::invalid_argument(
        "CUDA FFA time series device_id must match program device_id");
  }
  const FfaBatchSearchResult batch = run_ffa_batch_cuda(
      program,
      CudaTimeSeriesBatchView{
          .data = time_series.data,
          .nseries = 1,
          .nsamples = time_series.count,
          .device_id = time_series.device_id,
      },
      options);
  FfaSearchResult result;
  result.peaks.reserve(batch.peaks.size());
  for (const FfaBatchPeak& peak : batch.peaks) {
    if (peak.series_index != 0) {
      throw std::logic_error("CUDA FFA single-series result has invalid index");
    }
    result.peaks.push_back(peak.peak);
  }
  return result;
}

FfaSearchResult search_ffa_cuda(
    CudaSpan<const float> time_series,
    const FfaSearchPlan& plan,
    const FfaSearchOptions& options,
    const CudaFfaProgramOptions& program_options,
    const CudaFfaExecutionOptions& execution_options) {
  if (time_series.data == nullptr || time_series.count == 0) {
    throw std::invalid_argument("CUDA FFA time series must not be empty");
  }
  if (time_series.device_id != program_options.device_id) {
    throw std::invalid_argument(
        "CUDA FFA time series device_id must match program device_id");
  }
  CudaFfaProgram program(plan, program_options, execution_options);
  return search_ffa_cuda(program, time_series, options);
}
