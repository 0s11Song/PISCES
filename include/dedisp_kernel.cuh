#pragma once

#include "common.h"

// Reproduce the cleaned-gulp EOF padding in a channel-major device buffer.
void launch_dedisp_reflection(float* input, int nchans, size_t pitch,
                             int copied, int valid, int gulp,
                             int padded, cudaStream_t stream);

// Search dedispersion kernel launch
void launch_dedisp_search(
    const float* d_transposed, // [nchans, actualgulpsize]
    float* d_out,              // [ndms, outgulp]
    const float* d_delay_table,// [nchans]
    const float* d_dm_table,   // [ndms]
    int nchans,
    int ndms,
    int sumNsamp,
    size_t actualgulpsize,
    size_t max_delay,          // upper bound on rounded nonnegative delays
    int outgulp,
    cudaStream_t stream = 0,
    int dm_group = 1            // 1/2/4/8 adjacent DMs; 0 restores time-first downsampling
);

