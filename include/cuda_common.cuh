#pragma once

#include "common.h"

// Unpack and convert directly to Stokes I (pol0 + pol1 if npol >= 2)
void launch_unpack_to_stokes_i(
    const void* d_raw,
    float* d_out,
    int nbits,
    int npol,
    size_t nsamp,
    int nchan,
    cudaStream_t stream = 0
);

// Unpack and convert kernels
void launch_unpack_to_float(
    const void* d_raw,
    float* d_out,
    int nbits,
    size_t nsamp,
    int nchan,
    cudaStream_t stream = 0
);

// Sum polarizations: out[s * nchan + ch] = (pol0 + pol1) * weight[ch]
void launch_sum_pol(
    const float* d_in,
    float* d_out,
    const float* d_weights,
    size_t nsamp,
    int npol,
    int nchan,
    cudaStream_t stream = 0
);

// Directly convert uint8 2D (nsamp, nchan) to float32
void launch_u8_to_float(
    const uint8_t* d_in,
    float* d_out,
    size_t total_elements,
    cudaStream_t stream = 0
);

// Compute mean per channel
void launch_channel_mean(
    const float* d_data,
    float* d_means,
    int nsamp,
    int nchan,
    cudaStream_t stream = 0
);

// Apply channel mask: normal mask replaced with replacement value, zero mask set to 0
void launch_apply_channel_mask(
    float* d_data,
    const uint8_t* d_mask,
    float replacement_val,
    int nsamp,
    int nchan,
    cudaStream_t stream = 0
);

// Zero-DM simple: subtracts sample mean across channels
void launch_zerodm_simple(
    float* d_data,
    const int* d_zap_mask,
    int valid_count,
    float bandpass,
    int nsamp,
    int nchan,
    cudaStream_t stream = 0
);

// Zero-DM PRESTO weighted: data[i] - chanwts[ch] * zerodm + bandpass[ch]
void launch_zerodm_weighted(
    float* d_data,
    const float* d_bandpass,
    const float* d_chanwts,
    const int* d_zap_mask,
    int nsamp,
    int nchan,
    cudaStream_t stream = 0
);

// Fast shared-memory 2D matrix transpose: (nsamp, nchan) -> (nchan, nsamp)
void launch_transpose(
    const float* d_in,
    float* d_out,
    int width,   // input columns (nchan)
    int height,  // input rows (nsamp)
    cudaStream_t stream = 0,
    size_t output_pitch = 0
);

// Per-sample validity (DAT_WTS and EOF), static zap and IQRM share one mask.
void launch_preprocess_stokes(float* data, const uint8_t* valid, const int* zap,
    const uint8_t* iqrm, bool zerodm, int nsamp, int nchan, cudaStream_t stream = 0);
