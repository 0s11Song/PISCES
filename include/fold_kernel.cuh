#pragma once

#include "common.h"

// Subband dedispersion for candidate folding
void launch_subband_dedisp(
    const float* d_transposed,     // [nchans, actualgulpsize]
    float* d_subband_out,          // [ntrials, nsubbands, outgulp]
    const float* d_delay_table,    // [nchans]
    const float* d_cand_dm,        // [ntrials]
    int nchans,
    int nsubbands,
    int ntrials,
    int sumNsamp,
    size_t actualgulpsize,
    int outgulp,
    int reverse_band,              // 0: ascending, 1: descending
    cudaStream_t stream = 0,
    bool inverse_dm = false       // full alignment to fmin; output has residual DM=0
);

// Exact phase plan calculation kernel
void launch_make_phase_plan_exact(
    int gulp_size,
    double dt,
    double tlo,
    const double* d_startphs,
    const double* d_phaseadded,
    const double* d_f0,
    const double* d_fdot,
    const double* d_fdotdot,
    int nsub,
    int ntrials,
    double* d_phase_start,
    double* d_phase_delta,
    int* d_ndump,
    double* d_last_boundary,
    double* d_final_phase,
    double* d_final_phaseadded,
    cudaStream_t stream = 0
);

// Parallel exact profile folding kernel
void launch_fold_kernel_parallel_exact(
    float* d_data,                 // [ntrials, nsub, row_stride]
    int gulp_size,
    double* d_prof,                // [ntrials, nsub, numprof]
    int numprof,
    double* d_startphs,            // [ntrials, nsub]
    double* d_buffer,              // actual drizzle exposure [ntrials, numprof]
    double* d_phaseadded,          // [ntrials, nsub]
    double* d_stats,                // [ntrials, nsub, 8]
    int nsub,
    int ntrials,
    int row_stride,
    const double* d_phase_start,
    const double* d_phase_delta,
    const int* d_ndump,
    const double* d_last_boundary,
    const double* d_final_phase,
    const double* d_final_phaseadded,
    int subtract_runavg,
    double* d_weight_sq,           // [trial][bin] squared sample weights, shared by subbands
    cudaStream_t stream = 0
);

// Accumulate squared sample weights at a derived resolution from the same phase plan.
void launch_fold_weight_sq(const double* phase_start, const double* phase_delta,
                           int samples, int ntrials, int nbin, double* weight_sq,
                           cudaStream_t stream = 0);
