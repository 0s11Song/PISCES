#include "gaffa/time_series_cuda.h"

#include "gaffa/time_series.h"

#include <cuda_runtime.h>

#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace gaffa {
namespace {

__global__ void downsample_weighted_sum_float_kernel(
    const float* input,
    std::size_t input_nsamples,
    float* output,
    std::size_t output_nsamples,
    double factor) {
  const std::size_t output_index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t series = blockIdx.y;
  if (output_index >= output_nsamples) {
    return;
  }

  const double start = static_cast<double>(output_index) * factor;
  const double end = start + factor;
  const auto first_input = static_cast<std::size_t>(floor(start));
  const auto last_input = static_cast<std::size_t>(
      fmin(floor(end), static_cast<double>(input_nsamples - 1)));

  const auto first_weight =
      static_cast<float>(static_cast<double>(first_input + 1) - start);
  const auto last_weight =
      static_cast<float>(end - static_cast<double>(last_input));

  const float* series_input = input + series * input_nsamples;
  float sum = first_weight * series_input[first_input];
  for (std::size_t input_index = first_input + 1; input_index < last_input;
       ++input_index) {
    sum += series_input[input_index];
  }
  sum += last_weight * series_input[last_input];

  output[series * output_nsamples + output_index] = sum;
}

__device__ __forceinline__ float indexed_sample(
    const float* series_input, const std::int32_t* indices,
    std::size_t input_index, std::size_t input_nsamples) {
  const std::int32_t source = indices[input_index];
  return source >= 0 && static_cast<std::size_t>(source) < input_nsamples
      ? series_input[source] : 0.0f;
}

__global__ void downsample_weighted_sum_indexed_kernel(
    const float* input,
    const std::int32_t* indices,
    std::size_t input_nsamples,
    float* output,
    std::size_t output_nsamples,
    double factor) {
  const std::size_t output_index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t series = blockIdx.y;
  if (output_index >= output_nsamples) return;
  const float* series_input = input + series * input_nsamples;
  if (factor == 1.0) {
    output[series * output_nsamples + output_index] =
        indexed_sample(series_input, indices, output_index, input_nsamples);
    return;
  }
  // Match the legacy weighted-sum kernel's boundaries, float weights and
  // accumulation order, including a zero-weight endpoint read.
  const double start = static_cast<double>(output_index) * factor;
  const double end = start + factor;
  const auto first_input = static_cast<std::size_t>(floor(start));
  const auto last_input = static_cast<std::size_t>(
      fmin(floor(end), static_cast<double>(input_nsamples - 1)));
  const auto first_weight =
      static_cast<float>(static_cast<double>(first_input + 1) - start);
  const auto last_weight =
      static_cast<float>(end - static_cast<double>(last_input));
  float sum = first_weight * indexed_sample(series_input, indices, first_input, input_nsamples);
  for (std::size_t input_index = first_input + 1; input_index < last_input; ++input_index) {
    sum += indexed_sample(series_input, indices, input_index, input_nsamples);
  }
  sum += last_weight * indexed_sample(series_input, indices, last_input, input_nsamples);
  output[series * output_nsamples + output_index] = sum;
}

__global__ void downsample_weighted_sum_indexed_tiled_kernel(
    const float* input,
    const std::int32_t* indices,
    std::size_t input_nsamples,
    std::size_t nseries,
    float* output,
    std::size_t output_nsamples,
    double factor,
    std::size_t outputs_per_block,
    std::size_t series_per_block,
    std::size_t tile_capacity) {
  // Pad each DM plane by one float to avoid identical bank alignment.
  extern __shared__ float warped_tile[];
  const std::size_t first_output = blockIdx.x * outputs_per_block;
  const std::size_t first_series = blockIdx.y * series_per_block;
  const std::size_t stop_output = min(first_output + outputs_per_block, output_nsamples);
  const auto first_input = static_cast<std::size_t>(floor(static_cast<double>(first_output) * factor));
  const double final_start = static_cast<double>(stop_output - 1) * factor;
  const auto last_input = static_cast<std::size_t>(
      fmin(floor(final_start + factor), static_cast<double>(input_nsamples - 1)));
  const std::size_t tile_samples = last_input - first_input + 1;
  // Adjacent threads fetch adjacent warped coordinates once, sharing map loads
  // across this DM tile. Only this small tile is materialized in shared memory.
  for (std::size_t local = threadIdx.x; local < tile_samples; local += blockDim.x) {
    const std::int32_t source = indices[first_input + local];
    const std::size_t slot = local;
    for (std::size_t series = 0; series < series_per_block; ++series) {
      if (first_series + series < nseries) {
        warped_tile[series * (tile_capacity + 1) + slot] =
            source >= 0 && static_cast<std::size_t>(source) < input_nsamples ?
            input[(first_series + series) * input_nsamples + source] : 0.0f;
      }
    }
  }
  __syncthreads();
  const std::size_t output_lane = threadIdx.x % outputs_per_block;
  const std::size_t series_lane = threadIdx.x / outputs_per_block;
  const std::size_t output_index = first_output + output_lane;
  if (series_lane >= series_per_block || first_series + series_lane >= nseries ||
      output_index >= stop_output) return;
  const double start = static_cast<double>(output_index) * factor;
  const double end = start + factor;
  const auto first = static_cast<std::size_t>(floor(start));
  const auto last = static_cast<std::size_t>(
      fmin(floor(end), static_cast<double>(input_nsamples - 1)));
  const auto first_weight = static_cast<float>(static_cast<double>(first + 1) - start);
  const auto last_weight = static_cast<float>(end - static_cast<double>(last));
  const float* series_tile = warped_tile + series_lane * (tile_capacity + 1);
  float sum = first_weight * series_tile[first - first_input];
  for (std::size_t i = first + 1; i < last; ++i) {
    sum += series_tile[i - first_input];
  }
  sum += last_weight * series_tile[last - first_input];
  output[(first_series + series_lane) * output_nsamples + output_index] = sum;
}

__global__ void convert_uint32_to_float_kernel(const std::uint32_t* input,
                                                std::size_t count,
                                                float* output) {
  const std::size_t index =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index < count) {
    output[index] = static_cast<float>(input[index]);
  }
}

std::size_t checked_multiply(std::size_t lhs,
                             std::size_t rhs,
                             const char* message) {
  if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw std::overflow_error(message);
  }
  return lhs * rhs;
}

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void validate_launch_options(const CudaLaunchOptions& options) {
  if (options.device_id < 0) {
    throw std::invalid_argument("CUDA launch device_id must be >= 0");
  }
  if (options.threads_per_block == 0) {
    throw std::invalid_argument("CUDA launch threads_per_block must be > 0");
  }
}

unsigned int checked_grid_dim(std::size_t value, const char* message) {
  if (value == 0 ||
      value > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
    throw std::overflow_error(message);
  }
  return static_cast<unsigned int>(value);
}

void validate_downsample_arguments(CudaTimeSeriesBatchView input,
                                   double factor,
                                   CudaSpan<float> output,
                                   const CudaLaunchOptions& options) {
  if (input.data == nullptr) {
    throw std::invalid_argument(
        "CUDA weighted downsample input data must not be null");
  }
  if (input.nseries == 0) {
    throw std::invalid_argument(
        "CUDA weighted downsample input nseries must be > 0");
  }
  if (input.nsamples == 0) {
    throw std::invalid_argument(
        "CUDA weighted downsample input nsamples must be > 0");
  }
  validate_launch_options(options);
  if (input.device_id != options.device_id ||
      output.device_id != options.device_id) {
    throw std::invalid_argument(
        "CUDA weighted downsample device ids must match launch device_id");
  }
  if (output.data == nullptr) {
    throw std::invalid_argument(
        "CUDA weighted downsample output data must not be null");
  }
  const std::size_t output_nsamples = downsampled_size(input.nsamples, factor);
  const std::size_t expected_output = checked_multiply(
      input.nseries, output_nsamples,
      "CUDA weighted downsample output element count overflow");
  if (output.count != expected_output) {
    throw std::invalid_argument(
        "CUDA weighted downsample output size must match nseries * "
        "downsampled_size");
  }
}

void validate_convert_arguments(CudaSpan<const std::uint32_t> input,
                                std::size_t nseries,
                                std::size_t nsamples,
                                CudaSpan<float> output,
                                const CudaLaunchOptions& options) {
  validate_launch_options(options);
  if (input.data == nullptr || output.data == nullptr) {
    throw std::invalid_argument(
        "CUDA time-series conversion input and output data must not be null");
  }
  if (nseries == 0 || nsamples == 0) {
    throw std::invalid_argument(
        "CUDA time-series conversion nseries and nsamples must be > 0");
  }
  if (input.device_id != options.device_id ||
      output.device_id != options.device_id) {
    throw std::invalid_argument(
        "CUDA time-series conversion device ids must match launch device_id");
  }
  const std::size_t count = checked_multiply(
      nseries, nsamples, "CUDA time-series conversion element count overflow");
  if (input.count != count || output.count != count) {
    throw std::invalid_argument(
        "CUDA time-series conversion spans must match nseries * nsamples");
  }
}

}  // namespace

void downsample_weighted_sum_cuda(CudaTimeSeriesBatchView input,
                                  double factor,
                                  CudaSpan<float> output,
                                  const CudaLaunchOptions& options) {
  validate_downsample_arguments(input, factor, output, options);
  check_cuda(cudaSetDevice(options.device_id), "cudaSetDevice");

  const std::size_t output_nsamples = downsampled_size(input.nsamples, factor);
  const auto threads = static_cast<unsigned int>(options.threads_per_block);
  const std::size_t x_blocks = (output_nsamples + threads - 1) / threads;
  const dim3 block(threads);
  const dim3 grid(
      checked_grid_dim(x_blocks, "CUDA weighted downsample grid x overflow"),
      checked_grid_dim(input.nseries,
                       "CUDA weighted downsample grid y overflow"));
  downsample_weighted_sum_float_kernel<<<grid, block, 0, options.stream>>>(
      input.data, input.nsamples, output.data, output_nsamples, factor);
  check_cuda(cudaGetLastError(), "downsample_weighted_sum_cuda kernel launch");
  if (options.synchronize_after_call) {
    check_cuda(cudaStreamSynchronize(options.stream),
               "downsample_weighted_sum_cuda synchronize");
  }
}

void downsample_weighted_sum_indexed_cuda(
    CudaTimeSeriesBatchView input,
    CudaSpan<const std::int32_t> indices,
    double factor,
    CudaSpan<float> output,
    const CudaLaunchOptions& options) {
  validate_launch_options(options);
  if (input.data == nullptr || output.data == nullptr || input.nsamples == 0 ||
      input.nseries == 0 || input.device_id != options.device_id ||
      output.device_id != options.device_id || indices.device_id != options.device_id ||
      indices.data == nullptr || indices.count != input.nsamples ||
      !std::isfinite(factor) || factor < 1.0) {
    throw std::invalid_argument("Invalid indexed CUDA weighted downsample input, map or device");
  }
  const std::size_t output_nsamples = factor == 1.0 ? input.nsamples :
      downsampled_size(input.nsamples, factor);
  if (output.count != checked_multiply(input.nseries, output_nsamples,
                                       "Indexed CUDA weighted downsample size overflow")) {
    throw std::invalid_argument("Indexed CUDA weighted downsample output size mismatch");
  }
  check_cuda(cudaSetDevice(options.device_id), "cudaSetDevice");
  const auto threads = static_cast<unsigned int>(options.threads_per_block);
  const std::size_t x_blocks = (output_nsamples + threads - 1) / threads;
  const dim3 block(threads);
  const dim3 grid(checked_grid_dim(x_blocks, "Indexed downsample grid x overflow"),
                  checked_grid_dim(input.nseries, "Indexed downsample grid y overflow"));
  if (factor > 1.0 && factor <= 8190.0 && options.threads_per_block >= 128) {
    const std::size_t tile_capacity = factor <= 2046.0 ? 2048 :
                                      factor <= 4094.0 ? 4096 : 8192;
    const std::size_t series_per_block = 8192 / tile_capacity;
    const std::size_t outputs_per_block = std::min<std::size_t>(32,
        static_cast<std::size_t>(floor(static_cast<double>(tile_capacity - 2) / factor)));
    const dim3 tiled_grid(
        checked_grid_dim((output_nsamples + outputs_per_block - 1) / outputs_per_block,
                         "Indexed tiled downsample grid x overflow"),
        checked_grid_dim((input.nseries + series_per_block - 1) / series_per_block,
                         "Indexed tiled downsample grid y overflow"));
    downsample_weighted_sum_indexed_tiled_kernel<<<tiled_grid, 128, (8192 + 4) * sizeof(float), options.stream>>>(
        input.data, indices.data, input.nsamples, input.nseries, output.data,
        output_nsamples, factor, outputs_per_block, series_per_block, tile_capacity);
  } else {
    downsample_weighted_sum_indexed_kernel<<<grid, block, 0, options.stream>>>(
        input.data, indices.data, input.nsamples, output.data, output_nsamples, factor);
  }
  check_cuda(cudaGetLastError(), "downsample_weighted_sum_indexed_cuda kernel launch");
  if (options.synchronize_after_call) {
    check_cuda(cudaStreamSynchronize(options.stream),
               "downsample_weighted_sum_indexed_cuda synchronize");
  }
}

void convert_time_series_batch_to_float_cuda(
    CudaSpan<const std::uint32_t> input,
    std::size_t nseries,
    std::size_t nsamples,
    CudaSpan<float> output,
    const CudaLaunchOptions& options) {
  validate_convert_arguments(input, nseries, nsamples, output, options);
  check_cuda(cudaSetDevice(options.device_id), "cudaSetDevice");
  const std::size_t count = nseries * nsamples;
  const auto threads = static_cast<unsigned int>(options.threads_per_block);
  const std::size_t blocks = (count + threads - 1) / threads;
  convert_uint32_to_float_kernel<<<
      checked_grid_dim(blocks, "CUDA time-series conversion grid overflow"),
      threads, 0, options.stream>>>(input.data, count, output.data);
  check_cuda(cudaGetLastError(), "CUDA time-series conversion kernel launch");
  if (options.synchronize_after_call) {
    check_cuda(cudaStreamSynchronize(options.stream),
               "CUDA time-series conversion synchronize");
  }
}

}  // namespace gaffa
