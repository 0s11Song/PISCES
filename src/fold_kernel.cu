#include "fold_kernel.cuh"
#include <cassert>

// ==================== Double atomicAdd ====================
#if __CUDA_ARCH__ < 600
__device__ double atomicAdd_double(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        double new_val = __longlong_as_double(assumed) + val;
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(new_val));
    } while (assumed != old);
    return __longlong_as_double(old);
}
#else
__device__ double atomicAdd_double(double* address, double val) {
    return atomicAdd(address, val);
}
#endif

// ==================== Subband Dedispersion Kernel ====================

template <int SUM_NSAMP>
__global__ void subband_dedisp_kernel(
    const float* __restrict__ I,
    float* __restrict__ out,
    const float* __restrict__ delay_table,
    const float* __restrict__ DM_table,
    int nchans,
    int nsubbands,
    int ntrials,
    size_t actualgulpsize,
    int outgulp,
    int reverse_band,
    int sumNsamp,
    bool inverse_dm
) {
    int Tidx = blockIdx.x * blockDim.x + threadIdx.x;
    int trial = blockIdx.y;
    int sub = blockIdx.z;

    if (Tidx >= outgulp || trial >= ntrials || sub >= nsubbands) return;

    float DM = DM_table[trial];
    int nchanpersub = nchans / nsubbands;

    int hifreq_chan;
    if (reverse_band == 0) {
        hifreq_chan = (sub + 1) * nchanpersub - 1;
    } else {
        hifreq_chan = sub * nchanpersub;
    }
    float ref_delay = inverse_dm ? 0.0f : delay_table[hifreq_chan];

    const int samples = SUM_NSAMP > 0 ? SUM_NSAMP : sumNsamp;
    size_t t_base = (size_t)Tidx * samples;
    float acc = 0.0f;

    for (int ch = sub * nchanpersub; ch < (sub + 1) * nchanpersub; ++ch) {
        int delay = __float2int_rn(DM * (delay_table[ch] - ref_delay));
        assert(delay >= 0 && t_base + (size_t)delay + samples <= actualgulpsize);
        const float* chan_ptr = I + (size_t)ch * actualgulpsize + t_base + delay;

        #pragma unroll
        for (int s = 0; s < samples; ++s) {
            acc += chan_ptr[s];
        }
    }

    int out_subband = (reverse_band == 0) ? sub : (nsubbands - 1 - sub);
    size_t out_idx = ((size_t)trial * nsubbands + out_subband) * outgulp + Tidx;
    out[out_idx] = acc;
}

void launch_subband_dedisp(
    const float* d_transposed,
    float* d_subband_out,
    const float* d_delay_table,
    const float* d_cand_dm,
    int nchans,
    int nsubbands,
    int ntrials,
    int sumNsamp,
    size_t actualgulpsize,
    int outgulp,
    int reverse_band,
    cudaStream_t stream,
    bool inverse_dm
) {
    if (outgulp <= 0 || ntrials <= 0) return;
    dim3 block(128, 1, 1);
    dim3 grid((outgulp + 127) / 128, ntrials, nsubbands);

    if (sumNsamp == 1) {
        subband_dedisp_kernel<1><<<grid, block, 0, stream>>>(
            d_transposed, d_subband_out, d_delay_table, d_cand_dm,
            nchans, nsubbands, ntrials, actualgulpsize, outgulp, reverse_band, sumNsamp, inverse_dm
        );
    } else if (sumNsamp == 2) {
        subband_dedisp_kernel<2><<<grid, block, 0, stream>>>(
            d_transposed, d_subband_out, d_delay_table, d_cand_dm,
            nchans, nsubbands, ntrials, actualgulpsize, outgulp, reverse_band, sumNsamp, inverse_dm
        );
    } else if (sumNsamp == 4) {
        subband_dedisp_kernel<4><<<grid, block, 0, stream>>>(
            d_transposed, d_subband_out, d_delay_table, d_cand_dm,
            nchans, nsubbands, ntrials, actualgulpsize, outgulp, reverse_band, sumNsamp, inverse_dm
        );
    } else {
        subband_dedisp_kernel<0><<<grid, block, 0, stream>>>(
            d_transposed, d_subband_out, d_delay_table, d_cand_dm,
            nchans, nsubbands, ntrials, actualgulpsize, outgulp, reverse_band, sumNsamp, inverse_dm
        );
    }
    CUDA_CHECK(cudaGetLastError());
}

// ==================== Exact Phase Plan Kernel ====================

__device__ double phase_step(double t, double span, double f0, double fdot, double fdotdot) {
    // Integrate the quadratic frequency over the interval starting at t.
    if (fdotdot == 0.0)
        return span * fma(span, 0.5 * fdot, fma(fdot, t, f0));

    // Compensate the inner Horner term so a nearly stationary spin keeps
    // its small frequency after cancellation with f0.
    const double curvature = 0.5 * fdotdot;
    const double quad = __dmul_rn(curvature, t);
    const double slope = __dadd_rn(fdot, quad);
    const double recovered_quad = slope - fdot;
    const double sum_error = (fdot - (slope - recovered_quad)) + (quad - recovered_quad);
    const double slope_error = fma(curvature, t, -quad) + sum_error;
    const double frequency = fma(slope_error, t, fma(slope, t, f0));
    const double change = fma(span, fdotdot / 6.0, 0.5 * fma(fdotdot, t, fdot));
    return span * fma(span, change, frequency);
}

__global__ void make_phase_plan_kernel_exact(
    int gulp_size,
    double dt,
    double tlo,
    const double* __restrict__ startphs,
    const double* __restrict__ phaseadded,
    const double* __restrict__ fo,
    const double* __restrict__ fdot,
    const double* __restrict__ fdotdot,
    int nsub,
    int ntrials,
    double* __restrict__ phase_start,
    double* __restrict__ phase_delta,
    int* __restrict__ ndump,
    double* __restrict__ last_boundary,
    double* __restrict__ final_phase,
    double* __restrict__ final_phaseadded
) {
    const int trial = blockIdx.x;
    if (trial >= ntrials) return;

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;

    const double current_fo = fo[trial];
    const double spin_fdot = fdot[trial];
    const double spin_fdotdot = fdotdot[trial];
    const double current_fdot = spin_fdot / 2.0;
    const double current_fdotdot = spin_fdotdot / 6.0;
    const double start_phase = 0.0; // Coefficients are defined at the observation epoch.
    (void)startphs; (void)nsub;
    const double phaseadded0 = phaseadded[trial * nsub];
    const double T0 = tlo;
    const double phase0 = T0 * (T0 * (T0 * current_fdotdot + current_fdot) + current_fo) + start_phase;
    const size_t phase_offset = (size_t)trial * gulp_size;

    for (int ii = tid; ii < gulp_size; ii += block_size) {
        const double Ta = tlo + (double)ii * dt;
        const double pha = Ta * (Ta * (Ta * current_fdotdot + current_fdot) + current_fo) + start_phase;
        phase_start[phase_offset + ii] = pha;
        phase_delta[phase_offset + ii] = phase_step(Ta, dt, current_fo, spin_fdot, spin_fdotdot);
    }

    if (tid == 0) {
        const double duration = (double)gulp_size * dt;
        const double Tend = tlo + duration;
        const double phase_end = Tend * (Tend * (Tend * current_fdotdot + current_fdot) + current_fo) + start_phase;
        const double total_added = phaseadded0 + phase_step(T0, duration, current_fo, spin_fdot, spin_fdotdot);
        int dumps = (int)floor(total_added + 1e-12);
        if (dumps < 0) dumps = 0;
        ndump[trial] = dumps;
        final_phase[trial] = phase_end;
        final_phaseadded[trial] = total_added - (double)dumps;
        if (dumps > 0) {
            last_boundary[trial] = phase0 + ((double)dumps - phaseadded0);
        } else {
            last_boundary[trial] = 0.0;
        }
    }
}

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
    cudaStream_t stream
) {
    int tpb = 256;
    dim3 grid(ntrials);
    make_phase_plan_kernel_exact<<<grid, tpb, 0, stream>>>(
        gulp_size, dt, tlo, d_startphs, d_phaseadded, d_f0, d_fdot, d_fdotdot,
        nsub, ntrials, d_phase_start, d_phase_delta, d_ndump, d_last_boundary,
        d_final_phase, d_final_phaseadded
    );
    CUDA_CHECK(cudaGetLastError());
}

// ==================== Parallel Exact Folding Kernel ====================

__global__ void fold_kernel_parallel_exact(
    float* __restrict__ data,
    int gulp_size,
    double* __restrict__ prof,
    int numprof,
    double* __restrict__ startphs,
    double* __restrict__ buffer,
    double* __restrict__ phaseadded,
    double* __restrict__ stats,
    int nsub,
    int ntrials,
    int row_stride,
    const double* __restrict__ phase_start,
    const double* __restrict__ phase_delta,
    const int* __restrict__ ndump,
    const double* __restrict__ last_boundary,
    const double* __restrict__ final_phase,
    const double* __restrict__ final_phaseadded,
    int subtract_runavg,
    double* __restrict__ weight_sq
) {
    const int trial = blockIdx.y;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const bool accumulate_coverage = row == 0;

    if (trial >= ntrials || row >= nsub) return;

    extern __shared__ double smem[];
    double* s_sum = smem;
    double* s_sum_sq = s_sum + block_size;
    double* s_prof_bins = s_sum_sq + block_size;
    double* s_buf_bins = s_prof_bins + numprof;

    for (int j = tid; j < numprof; j += block_size) {
        s_prof_bins[j] = 0.0;
        if (accumulate_coverage) s_buf_bins[j] = 0.0;
    }
    __syncthreads();

    double local_sum = 0.0;
    double local_sum_sq = 0.0;
    const size_t data_trial_offset = (size_t)trial * nsub * row_stride;
    float* row_data = data + data_trial_offset + (size_t)row * row_stride;

    for (int ii = tid; ii < gulp_size; ii += block_size) {
        double val = (double)row_data[ii];
        local_sum += val;
        local_sum_sq += val * val;
    }
    s_sum[tid] = local_sum;
    s_sum_sq[tid] = local_sum_sq;
    __syncthreads();

    for (int s = block_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sum_sq[tid] += s_sum_sq[tid + s];
        }
        __syncthreads();
    }

    (void)last_boundary; (void)ndump;
    const size_t phase_offset = (size_t)trial * gulp_size;
    const double profbinwidth = 1.0 / (double)numprof;
    const double runavg_mean = (subtract_runavg != 0) ? s_sum[0] / fmax((double)gulp_size, 1.0) : 0.0;

    for (int ii = tid; ii < gulp_size; ii += block_size) {
        const double x = phase_start[phase_offset + ii];
        const double dphi = phase_delta[phase_offset + ii];
        if (dphi <= 0.0) continue;

        const double b = x + dphi;
        const double val = (double)row_data[ii] - runavg_mean;
        

        double curbin = (x - floor(x)) * (double)numprof;
        double rem = dphi;
        int segments = 0;

        while (rem > 1e-12) {
            int icurbin = (int)floor(curbin + 1e-12);
            double dphs = ((double)(icurbin + 1) - curbin) * profbinwidth;

            icurbin %= numprof;
            if (icurbin < 0) icurbin += numprof;
            if (dphs > rem) dphs = rem;
            if (dphs <= 0.0) break;

            rem -= dphs;
            if (dphs > 1e-15) {
                const double weight = dphs / dphi;
                atomicAdd_double(&s_prof_bins[icurbin], weight * val);
                // Every subband uses the same phase plan. Compute its exposure
                // once per candidate, including samples that revisit a bin.
                if (accumulate_coverage) {
                    atomicAdd_double(&s_buf_bins[icurbin], weight);
                    if (segments < numprof) {
                        double lo = icurbin * profbinwidth;
                        double at_end = floor(b)*profbinwidth + fmin(fmax(b-floor(b)-lo, 0.0), profbinwidth);
                        double at_start = floor(x)*profbinwidth + fmin(fmax(x-floor(x)-lo, 0.0), profbinwidth);
                        double total_weight = (at_end-at_start)/dphi;
                        atomicAdd_double(&weight_sq[(size_t)trial*numprof+icurbin], total_weight*total_weight);
                    }
                }
            }
            ++segments;

            curbin += dphs * (double)numprof;
        }
    }
    __syncthreads();

    const size_t trial_offset = (size_t)trial * nsub * numprof;
    const size_t row_offset = (size_t)row * numprof;
    double* row_prof = prof + trial_offset + row_offset;
    double* trial_buffer = buffer + (size_t)trial * numprof;

    for (int j = tid; j < numprof; j += block_size) {
        row_prof[j] += s_prof_bins[j];
        if (accumulate_coverage) trial_buffer[j] += s_buf_bins[j];
    }
    __syncthreads();

    if (tid == 0) {
        double* row_stats = stats + trial * nsub * 8 + row * 8;
        double prev_numdata = (double)row_stats[0];
        double prev_avg = (double)row_stats[1];
        double prev_var_sample = (double)row_stats[2];
        double prev_var_sum = prev_var_sample * fmax(prev_numdata - 1.0, 0.0);

        double new_count = (double)gulp_size;
        double new_sum = (subtract_runavg != 0) ? 0.0 : s_sum[0];
        double new_sum_sq = (subtract_runavg != 0)
            ? s_sum_sq[0] - s_sum[0] * s_sum[0] / fmax(new_count, 1.0)
            : s_sum_sq[0];
        new_sum_sq = fmax(new_sum_sq, 0.0);
        double new_avg = (new_count > 0.0) ? new_sum / new_count : 0.0;
        double total_count = prev_numdata + new_count;
        double delta = new_avg - prev_avg;
        double combined_avg = prev_avg + delta * new_count / fmax(total_count, 1.0);
        double new_var_sum = new_sum_sq - new_sum * new_sum / fmax(new_count, 1.0);
        double combined_var_sum = prev_var_sum + new_var_sum +
                                  delta * delta * prev_numdata * new_count / fmax(total_count, 1.0);

        row_stats[0] = total_count;
        row_stats[1] = combined_avg;
        row_stats[2] = (combined_var_sum / fmax(total_count - 1.0, 1.0));
        row_stats[3] = numprof;

        double prof_sum = 0.0;
        for (int j = 0; j < numprof; ++j)
            prof_sum += row_prof[j];
        double prof_avg = prof_sum / (double)numprof;

        double redchi = 0.0;
        for (int j = 0; j < numprof; ++j) {
            double diff = row_prof[j] - prof_avg;
            redchi += diff * diff;
        }

        double prof_var = (double)row_stats[2] * total_count * profbinwidth;
        row_stats[4] = prof_avg;
        row_stats[5] = prof_var;
        row_stats[6] = (prof_var > 1e-9) ? (redchi / (prof_var * (numprof - 1))) : 0.0f;

        const size_t phs_idx = (size_t)trial * nsub + row;
        startphs[phs_idx] = final_phase[trial];
        phaseadded[phs_idx] = final_phaseadded[trial];
    }
}

void launch_fold_kernel_parallel_exact(
    float* d_data,
    int gulp_size,
    double* d_prof,
    int numprof,
    double* d_startphs,
    double* d_buffer,
    double* d_phaseadded,
    double* d_stats,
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
    double* d_weight_sq,
    cudaStream_t stream
) {
    int tpb = 256;
    dim3 block(tpb);
    dim3 grid(nsub, ntrials);
    size_t shmem = (tpb * 2 + numprof * 2) * sizeof(double);

    fold_kernel_parallel_exact<<<grid, block, shmem, stream>>>(
        d_data, gulp_size, d_prof, numprof, d_startphs, d_buffer, d_phaseadded,
        d_stats, nsub, ntrials, row_stride, d_phase_start, d_phase_delta,
        d_ndump, d_last_boundary, d_final_phase, d_final_phaseadded,
        subtract_runavg, d_weight_sq
    );
    CUDA_CHECK(cudaGetLastError());
}

__global__ void fold_weight_sq_kernel(const double* __restrict__ phase_start,
                                      const double* __restrict__ phase_delta,
                                      int samples, int nbin, double* __restrict__ weight_sq) {
    extern __shared__ double weights[];
    for (int bin = threadIdx.x; bin < nbin; bin += blockDim.x) weights[bin] = 0.0;
    __syncthreads();

    const size_t offset = (size_t)blockIdx.x * samples;
    const double width = 1.0 / nbin;
    for (int i = threadIdx.x; i < samples; i += blockDim.x) {
        const double step = phase_delta[offset + i];
        if (step <= 1e-12) continue;
        const double phase = phase_start[offset + i];
        const double start = phase - floor(phase);
        const double end = start + step;
        const int first = (int)floor(start * nbin);
        const int stop = min(first + nbin, (int)ceil(fmin(end, 2.0) * nbin));
        if (stop == first + 1) {
            atomicAdd_double(&weights[first], 1.0);
            continue;
        }

        // Tally each bin once, including all turns in the sample interval
        // before squaring its weight. Fine-bin squares omit cross terms.
        const double turns = floor(end);
        const double tail = end - turns;
        for (int cell = first; cell < stop; ++cell) {
            const int bin = cell % nbin;
            const double low = bin * width;
            const double begin = fmin(fmax(start - low, 0.0), width);
            const double finish = fmin(fmax(tail - low, 0.0), width);
            const double weight = (turns * width + finish - begin) / step;
            atomicAdd_double(&weights[bin], weight * weight);
        }
    }
    __syncthreads();
    for (int bin = threadIdx.x; bin < nbin; bin += blockDim.x)
        weight_sq[(size_t)blockIdx.x * nbin + bin] += weights[bin];
}

void launch_fold_weight_sq(const double* phase_start, const double* phase_delta,
                           int samples, int ntrials, int nbin, double* weight_sq,
                           cudaStream_t stream) {
    fold_weight_sq_kernel<<<ntrials, 256, nbin * sizeof(double), stream>>>(
        phase_start, phase_delta, samples, nbin, weight_sq);
    CUDA_CHECK(cudaGetLastError());
}
