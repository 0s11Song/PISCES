#include "dedisp_kernel.cuh"
#include <stdexcept>

namespace {
// The preferred unroll factor depends on the compiler. Keep it small for
// CUDA 11.3, which generates more register-heavy code for the wider loop.
#if __CUDACC_VER_MAJOR__ >= 13
constexpr int single_sample_unroll = 8;
#else
constexpr int single_sample_unroll = 4;
#endif

__global__ void reflect_dedisp_tail(float* input, size_t pitch, int copied,
                                    int valid, int gulp, int padded) {
    float* channel = input + size_t(blockIdx.y) * pitch;
    const int t = copied + blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= padded) return;

    // Read original samples even where the host algorithm would reflect
    // samples that it already copied into the short final gulp.
    int source = t < gulp ? t : gulp - 1 - (t - max(copied, gulp)) % gulp;
    if (source >= valid) source = valid - 1 - (source - valid) % valid;
    channel[t] = channel[source];
}
}

void launch_dedisp_reflection(float* input, int nchans, size_t pitch,
                             int copied, int valid, int gulp,
                             int padded, cudaStream_t stream) {
    if (copied >= padded) return;
    const dim3 grid((padded - copied + 255) / 256, nchans);
    reflect_dedisp_tail<<<grid, 256, 0, stream>>>(input, pitch, copied, valid, gulp, padded);
    CUDA_CHECK(cudaGetLastError());
}

// Highly optimized coalesced dedispersion kernel
// Group neighboring DMs at the same time tile for unit downsampling so their
// close channel delays can reuse data in cache.
// Block: (128, 1)

template <int SUM_NSAMP>
__global__ void dedisp_search_kernel(
    const float* __restrict__ I,
    float* __restrict__ out,
    const float* __restrict__ delay_table,
    const float* __restrict__ DM_table,
    int nchans,
    int ndms,
    size_t actualgulpsize,
    int outgulp
) {
    const unsigned time_tile = SUM_NSAMP == 1 ? blockIdx.y + blockIdx.z * gridDim.y : blockIdx.x;
    const unsigned Tidx = time_tile * blockDim.x + threadIdx.x;
    const int DMidx = SUM_NSAMP == 1 ? blockIdx.x : blockIdx.y;

    if (Tidx >= static_cast<unsigned>(outgulp) || DMidx >= ndms) return;

    float DM = DM_table[DMidx];
    size_t t_base = (size_t)Tidx * SUM_NSAMP;
    float acc = 0.0f;

    // Independent channel loads can overlap. Accumulate in original channel order.
    #pragma unroll (SUM_NSAMP == 1 ? single_sample_unroll : 1)
    for (int ch = 0; ch < nchans; ++ch) {
        int delay = __float2int_rn(DM * delay_table[ch]);
        const float* chan_ptr = I + (size_t)ch * actualgulpsize + t_base + delay;

        #pragma unroll
        for (int s = 0; s < SUM_NSAMP; ++s) {
            acc += chan_ptr[s];
        }
    }

    out[(size_t)DMidx * outgulp + Tidx] = acc;
}

// Keep independent accumulators for consecutive DMs in one thread. Each sum
// still uses the original channel order and the original rounded delay.
template <int SUM_NSAMP, int N>
__global__ void dedisp_grouped_kernel(const float* I, float* out, const float* delay,
                                      const float* DM, int nchans, int ndms,
                                      size_t pitch, int nt) {
    const unsigned tile = blockIdx.y + blockIdx.z * gridDim.y;
    const unsigned t = tile * blockDim.x + threadIdx.x;
    const int first = blockIdx.x * N;
    if (t >= static_cast<unsigned>(nt)) return;
    float dms[N], acc[N] = {};
#pragma unroll
    for (int d = 0; d < N; ++d) dms[d] = DM[min(first + d, ndms - 1)];
    const float* channel = I + size_t(t) * SUM_NSAMP;
#pragma unroll (SUM_NSAMP == 1 ? 2 : 1)
    for (int ch = 0; ch < nchans; ++ch) {
        const float factor = delay[ch];
#pragma unroll
        for (int d = 0; d < N; ++d) {
            const int shift = __float2int_rn(dms[d] * factor);
            const float* samples = channel + shift;
#pragma unroll
            for (int s = 0; s < SUM_NSAMP; ++s) acc[d] += samples[s];
        }
        channel += pitch;
    }
#pragma unroll
    for (int d = 0; d < N; ++d)
        if (first + d < ndms) out[size_t(first + d) * nt + t] = acc[d];
}

// Put adjacent DM groups on the fastest-changing grid axis. Blocks at the
// same time tile then reuse overlapping input cache lines, also when a
// thread sums multiple consecutive raw samples per output.
template <int SUM_NSAMP>
void launch_dedisp_grouped(const float* input, float* out, const float* delay,
                           const float* dm, int nchans, int ndms, size_t pitch,
                           int nt, int group, cudaStream_t stream) {
    constexpr int threads = 128;
    const unsigned tiles = (static_cast<unsigned>(nt) + threads - 1) / threads;
    const unsigned plane = std::min(tiles, 65535u);
    const dim3 grid((ndms + group - 1) / group, plane, (tiles + plane - 1) / plane);
    auto kernel = group == 8 ? dedisp_grouped_kernel<SUM_NSAMP, 8> :
                  group == 4 ? dedisp_grouped_kernel<SUM_NSAMP, 4> :
                  group == 2 ? dedisp_grouped_kernel<SUM_NSAMP, 2> :
                               dedisp_grouped_kernel<SUM_NSAMP, 1>;
    kernel<<<grid, threads, 0, stream>>>(input, out, delay, dm, nchans, ndms, pitch, nt);
}

template <int SUM_NSAMP>
void launch_dedisp_downsampled(const float* input, float* out, const float* delay,
                               const float* dm, int nchans, int ndms, size_t pitch,
                               int nt, int group, dim3 grid, dim3 block, cudaStream_t stream) {
    if (group > 0)
        launch_dedisp_grouped<SUM_NSAMP>(input, out, delay, dm, nchans, ndms,
                                         pitch, nt, group, stream);
    else
        dedisp_search_kernel<SUM_NSAMP><<<grid, block, 0, stream>>>(
            input, out, delay, dm, nchans, ndms, pitch, nt);
}

__global__ void dedisp_search_generic_kernel(
    const float* __restrict__ I,
    float* __restrict__ out,
    const float* __restrict__ delay_table,
    const float* __restrict__ DM_table,
    int nchans,
    int ndms,
    int sumNsamp,
    size_t actualgulpsize,
    int outgulp
) {
    int Tidx = blockIdx.x * blockDim.x + threadIdx.x;
    int DMidx = blockIdx.y;

    if (Tidx >= outgulp || DMidx >= ndms) return;

    float DM = DM_table[DMidx];
    size_t t_base = (size_t)Tidx * sumNsamp;
    float acc = 0.0f;

    for (int ch = 0; ch < nchans; ++ch) {
        int delay = __float2int_rn(DM * delay_table[ch]);
        const float* chan_ptr = I + (size_t)ch * actualgulpsize + t_base + delay;

        for (int s = 0; s < sumNsamp; ++s) {
            acc += chan_ptr[s];
        }
    }

    out[(size_t)DMidx * outgulp + Tidx] = acc;
}

void launch_dedisp_search(
    const float* d_transposed,
    float* d_out,
    const float* d_delay_table,
    const float* d_dm_table,
    int nchans,
    int ndms,
    int sumNsamp,
    size_t actualgulpsize,
    size_t max_delay,
    int outgulp,
    cudaStream_t stream,
    int dm_group
) {
    if (outgulp <= 0 || ndms <= 0) return;
    // The caller bounds every rounded delay by max_delay for the whole DM grid.
    if (max_delay > actualgulpsize || size_t(outgulp) * sumNsamp > actualgulpsize - max_delay)
        throw std::invalid_argument("Insufficient lookahead for dedispersion gulp");
    dim3 block(128, 1);
    const unsigned time_tiles = (static_cast<unsigned>(outgulp) + 127) / 128;
    dim3 grid(time_tiles, ndms);

    if (sumNsamp == 1) {
        const unsigned tiles_per_plane = std::min(time_tiles, 65535u);
        const dim3 dm_first_grid(ndms, tiles_per_plane, (time_tiles + tiles_per_plane - 1) / tiles_per_plane);
        if (dm_group > 1) {
            launch_dedisp_grouped<1>(d_transposed, d_out, d_delay_table, d_dm_table,
                nchans, ndms, actualgulpsize, outgulp, dm_group, stream);
        } else {
            dedisp_search_kernel<1><<<dm_first_grid, block, 0, stream>>>(
                d_transposed, d_out, d_delay_table, d_dm_table, nchans, ndms, actualgulpsize, outgulp
            );
        }
    } else if (sumNsamp == 2) {
        launch_dedisp_downsampled<2>(d_transposed, d_out, d_delay_table, d_dm_table,
            nchans, ndms, actualgulpsize, outgulp, dm_group, grid, block, stream);
    } else if (sumNsamp == 4) {
        launch_dedisp_downsampled<4>(d_transposed, d_out, d_delay_table, d_dm_table,
            nchans, ndms, actualgulpsize, outgulp, dm_group, grid, block, stream);
    } else if (sumNsamp == 8) {
        launch_dedisp_downsampled<8>(d_transposed, d_out, d_delay_table, d_dm_table,
            nchans, ndms, actualgulpsize, outgulp, dm_group, grid, block, stream);
    } else if (sumNsamp == 16) {
        launch_dedisp_downsampled<16>(d_transposed, d_out, d_delay_table, d_dm_table,
            nchans, ndms, actualgulpsize, outgulp, dm_group, grid, block, stream);
    } else if (sumNsamp == 32) {
        launch_dedisp_downsampled<32>(d_transposed, d_out, d_delay_table, d_dm_table,
            nchans, ndms, actualgulpsize, outgulp, dm_group, grid, block, stream);
    } else {
        dedisp_search_generic_kernel<<<grid, block, 0, stream>>>(
            d_transposed, d_out, d_delay_table, d_dm_table, nchans, ndms, sumNsamp, actualgulpsize, outgulp
        );
    }
    CUDA_CHECK(cudaGetLastError());
}
