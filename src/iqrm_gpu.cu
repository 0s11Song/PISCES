#include "iqrm_gpu.cuh"
#include <cub/device/device_segmented_radix_sort.cuh>
#include <climits>
#include <math_constants.h>
#include <stdexcept>

namespace {
void iqrm_check(cudaError_t error) {
    if(error!=cudaSuccess) throw std::runtime_error(std::string("IQRM CUDA: ")+cudaGetErrorString(error));
}

__global__ void reduce_sum_sumsq_kernel(
    const float* __restrict__ data,
    int NCHAN,
    size_t nsamp,
    double* __restrict__ sum_out,
    double* __restrict__ sumsq_out
) {
    int ch = blockIdx.x;
    if (ch >= NCHAN) return;

    double s = 0.0;
    double s2 = 0.0;

    for (size_t t = threadIdx.x; t < nsamp; t += blockDim.x) {
        double v = static_cast<double>(data[t * NCHAN + ch]);
        s += v;
        s2 += v * v;
    }

    extern __shared__ unsigned char smem_raw[];
    double* ssum = reinterpret_cast<double*>(smem_raw);
    double* ssumsq = ssum + blockDim.x;

    ssum[threadIdx.x] = s;
    ssumsq[threadIdx.x] = s2;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            ssum[threadIdx.x] += ssum[threadIdx.x + stride];
            ssumsq[threadIdx.x] += ssumsq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        sum_out[ch] = ssum[0];
        sumsq_out[ch] = ssumsq[0];
    }
}

__global__ void make_stat_from_sums_kernel(
    const double* __restrict__ sum,
    const double* __restrict__ sumsq,
    size_t W,
    int mode,
    float* __restrict__ x,
    int Csub
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Csub) return;

    double mean = sum[i] / double(W);
    if (mode == 0) {
        x[i] = static_cast<float>(mean);
    } else {
        double var = sumsq[i] / double(W) - mean * mean;
        if (var < 0.0) var = 0.0;
        x[i] = static_cast<float>(sqrt(var));
    }
}

/* Compute the lagged differences for all channels and lags. At the band
   edges, classic IQRM extends the channel statistic by its endpoint value,
   not by the endpoint of the *difference*. Invalid pairs go to the end of
   each sorted segment, so they cannot affect the quartiles. */
__global__ void lagged_differences(const float* stat, const uint8_t* ignore,
                                   const int* lags, int numchan, float* diff,
                                   bool physical_pairs) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= numchan) return;
    const int lag = lags[blockIdx.y];
    const int other = ii - lag;
    const int jj = max(0, min(numchan - 1, other));
    float value = CUDART_INF_F;
    if ((!physical_pairs || other == jj) &&
        (!ignore || (!ignore[ii] && !ignore[jj]))) {
        const float d = stat[ii] - stat[jj];
        if (isfinite(d)) value = d;
    }
    diff[size_t(blockIdx.y) * numchan + ii] = value;
}

/* The input is finite and sorted before the +infinity sentinels. Use the
   same linear interpolation and double-precision threshold as the host
   detector. Zero IQR is valid: the threshold is then the median. */
__device__ int num_finite(const float* sorted, int n) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (isfinite(sorted[mid])) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ double percentile(const float* sorted, int n, double q) {
    if (!n) return CUDART_NAN;
    const double pos = double(n - 1) * q;
    const int lo = int(pos), hi = int(ceil(pos));
    return __dadd_rn(double(sorted[lo]),
                    __dmul_rn(double(sorted[hi]) - double(sorted[lo]), pos - lo));
}

__global__ void lag_thresholds(const float* sorted, int numchan, int numlags,
                                double sigma, double2* limits) {
    const int lagidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (lagidx >= numlags) return;
    const float* segment = sorted + size_t(lagidx) * numchan;
    const int n = num_finite(segment, numchan);
    const double q1 = percentile(segment, n, .25);
    const double med = percentile(segment, n, .5);
    const double q3 = percentile(segment, n, .75);
    limits[lagidx] = make_double2(med, sigma * (q3 - q1) / 1.349);
}

/* Count each directed (casting channel, receiving channel) pair once.
   Different lags can clip to the same endpoint, but all other partners
   are unique. This matches the sets in the original Python IQRM. */
__global__ void count_votes(const float* diff, const double2* limits,
                             const int* lags, int numchan, int numlags,
                             uint8_t* flags, int* received, int* cast) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= numchan) return;
    int nvotes = 0;
    bool voted_first = false, voted_last = false;
    for (int ilag = 0; ilag < numlags; ++ilag) {
        const size_t idx = size_t(ilag) * numchan + ii;
        const float d = diff[idx];
        flags[idx] = 0;
        if (!isfinite(d) || !(double(d) - limits[ilag].x > limits[ilag].y))
            continue;
        const int jj = max(0, min(numchan - 1, ii - lags[ilag]));
        if (jj == 0) {
            if (voted_first) continue;
            voted_first = true;
        } else if (jj == numchan - 1) {
            if (voted_last) continue;
            voted_last = true;
        }
        flags[idx] = 1;
        ++nvotes;
        atomicAdd(cast + jj, 1);
    }
    received[ii] = nvotes;
}

__global__ void votes_to_mask(const uint8_t* flags, const int* lags,
                              const int* received, const int* cast,
                              int numchan, int numlags, uint8_t* mask) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= numchan) return;
    mask[ii] = 0;
    for (int ilag = 0; ilag < numlags; ++ilag) {
        if (!flags[size_t(ilag) * numchan + ii]) continue;
        const int jj = max(0, min(numchan - 1, ii - lags[ilag]));
        if (cast[jj] < received[ii]) {
            mask[ii] = 1;
            return;
        }
    }
}

/* Supplement classic IQRM near the band edges using only real channels
   towards the interior. Two distinct positive outliers at the requested
   lag threshold are required. Never use the extrapolated endpoint as
   evidence, nor flag a channel farther than one radius from either edge. */
__global__ void supplement_band_edges(const float* diff, const double2* limits,
                                       const int* lags, int numchan, int numlags,
                                       int radius, uint8_t* mask) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = min(radius, numchan / 2);
    if (ii >= numchan || (ii >= width && ii < numchan - width) || mask[ii]) return;
    const bool low_edge = ii < width;
    int votes = 0;
    for (int ilag = 0; ilag < numlags; ++ilag) {
        if ((low_edge && lags[ilag] >= 0) || (!low_edge && lags[ilag] <= 0))
            continue;
        const float d = diff[size_t(ilag) * numchan + ii];
        if (isfinite(d) && d > 0 && double(d) - limits[ilag].x > limits[ilag].y &&
            ++votes >= 2) {
            mask[ii] = 1;
            return;
        }
    }
}

/* The coarse and refined mean-channel tests and replacement median have
   the same exclusion and sorting rules as the channel statistics. */
__global__ void select_unmasked(const float* stat, const uint8_t* ignore,
                                int numchan, float* values) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii < numchan)
        values[ii] = (!ignore || !ignore[ii]) && isfinite(stat[ii])
                     ? stat[ii] : CUDART_INF_F;
}

__global__ void upper_outlier_limit(const float* sorted, int numchan,
                                    double sigma, double2* limit) {
    const int n = num_finite(sorted, numchan);
    const double q1 = percentile(sorted, n, .25);
    const double q3 = percentile(sorted, n, .75);
    const double med = percentile(sorted, n, .5);
    /* Unlike IQRM, GULP's supplementary mean tests require non-zero IQR. */
    *limit = make_double2(med, q3 > q1 ? sigma * (q3 - q1) / 1.349 : CUDART_NAN);
}

__global__ void flag_upper_outliers(const float* values, const double2* limit,
                                    int numchan, uint8_t* mask) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii < numchan)
        mask[ii] = isfinite(values[ii]) &&
                   double(values[ii]) > __dadd_rn(limit->x, limit->y);
}

__global__ void median_result(const float* sorted, int numchan, float* median) {
    *median = float(percentile(sorted, num_finite(sorted, numchan), .5));
}

std::vector<int> generate_lags(int radius, double geofactor) {
    std::vector<int> lags;
    for (int lag = 1; lag <= radius;) {
        lags.push_back(lag);
        lags.push_back(-lag);
        const double next = geofactor * lag;
        if (next >= double(radius) + 1 || lag == radius) break;
        lag = std::max(lag + 1, int(next));
    }
    return lags;
}

} // namespace

int iqrm_radius_channels(int nchan, const IqrmConfig& cfg) {
    if (nchan <= 0) throw std::invalid_argument("IQRM requires a positive channel count");
    if (cfg.radius_channels < 0 || cfg.radius_channels >= nchan)
        throw std::invalid_argument("Explicit IQRM radius must be in [1, nchan-1]; no explicit radius exists for nchan=1");
    if (cfg.radius_channels > 0) return cfg.radius_channels;
    if (!std::isfinite(cfg.radius_frac) || cfg.radius_frac <= 0 || cfg.radius_frac >= 1)
        throw std::invalid_argument("IQRM radius fraction must be finite and in (0,1)");
    if (nchan == 1) return 0;
    return std::min(nchan - 1, std::max(1, static_cast<int>(std::floor(cfg.radius_frac * static_cast<float>(nchan)))));
}

struct IqrmWorkspace::Impl {
    int nchan, device = 0, radius = 0;
    IqrmConfig cfg;
    cudaStream_t stream;
    std::vector<int> lags;
    double *sum = nullptr, *sumsq = nullptr;
    float *stat = nullptr, *diff = nullptr, *sorted = nullptr;
    double2* limits = nullptr;
    uint8_t* flags = nullptr;
    int *device_lags = nullptr, *offsets = nullptr, *recv = nullptr, *cast = nullptr;
    void* temporary = nullptr;
    size_t temporary_bytes = 0, one_sort_bytes = 0, lag_sort_bytes = 0;

    Impl(int channels, const IqrmConfig& config, cudaStream_t work_stream)
        : nchan(channels), cfg(config), stream(work_stream) {}

    void validate(cudaStream_t work_stream) {
        int current;
        iqrm_check(cudaGetDevice(&current));
        if (current != device || work_stream != stream)
            throw std::invalid_argument("IQRM workspace must run on its construction device and stream");
    }
    void sort(int num_segments) {
        size_t bytes = num_segments == 1 ? one_sort_bytes : lag_sort_bytes;
        iqrm_check(cub::DeviceSegmentedRadixSort::SortKeys(
            temporary, bytes, diff, sorted, nchan * num_segments, num_segments,
            offsets, offsets + 1, 0, 32, stream));
    }
    void release() noexcept {
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
        cudaStreamSynchronize(stream);
        for (void* p : {(void*)sum, (void*)sumsq, (void*)stat, (void*)diff,
                       (void*)sorted, (void*)limits, (void*)flags, (void*)device_lags,
                       (void*)offsets, (void*)recv, (void*)cast, temporary})
            cudaFree(p);
        if (previous != device) cudaSetDevice(previous);
    }
};

IqrmWorkspace::IqrmWorkspace(int nchan, const IqrmConfig& cfg, cudaStream_t stream) {
    const int radius = iqrm_radius_channels(nchan, cfg);
    if (!std::isfinite(cfg.nsigma) || cfg.nsigma <= 0 ||
        !std::isfinite(cfg.geofactor) || cfg.geofactor <= 0 ||
        (cfg.mode != 0 && cfg.mode != 1))
        throw std::invalid_argument("Invalid IQRM threshold, lag factor or mode");
    Impl* p = new Impl(nchan, cfg, stream);
    try {
        iqrm_check(cudaGetDevice(&p->device));
        p->radius = radius;
        p->lags = generate_lags(radius, cfg.geofactor);
        const size_t num_segments = std::max(size_t(1), p->lags.size());
        if (num_segments > size_t(INT_MAX) / nchan || num_segments > 65535)
            throw std::invalid_argument("Too many IQRM lags/channels");
        const size_t num_values = num_segments * nchan;
        iqrm_check(cudaMalloc(&p->sum, nchan * sizeof(double)));
        iqrm_check(cudaMalloc(&p->sumsq, nchan * sizeof(double)));
        iqrm_check(cudaMalloc(&p->stat, nchan * sizeof(float)));
        iqrm_check(cudaMalloc(&p->diff, num_values * sizeof(float)));
        iqrm_check(cudaMalloc(&p->sorted, num_values * sizeof(float)));
        iqrm_check(cudaMalloc(&p->limits, num_segments * sizeof(double2)));
        iqrm_check(cudaMalloc(&p->flags, num_values));
        iqrm_check(cudaMalloc(&p->recv, nchan * sizeof(int)));
        iqrm_check(cudaMalloc(&p->cast, nchan * sizeof(int)));
        if (!p->lags.empty()) {
            iqrm_check(cudaMalloc(&p->device_lags, p->lags.size() * sizeof(int)));
            iqrm_check(cudaMemcpyAsync(p->device_lags, p->lags.data(), p->lags.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        }
        std::vector<int> offsets_host(num_segments + 1);
        for (size_t i = 0; i <= num_segments; ++i) offsets_host[i] = i * nchan;
        iqrm_check(cudaMalloc(&p->offsets, offsets_host.size() * sizeof(int)));
        iqrm_check(cudaMemcpyAsync(p->offsets, offsets_host.data(), offsets_host.size() * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
        iqrm_check(cub::DeviceSegmentedRadixSort::SortKeys(
            nullptr, p->one_sort_bytes, p->diff, p->sorted, nchan, 1,
            p->offsets, p->offsets + 1, 0, 32, stream));
        iqrm_check(cub::DeviceSegmentedRadixSort::SortKeys(
            nullptr, p->lag_sort_bytes, p->diff, p->sorted, int(num_values),
            int(num_segments), p->offsets, p->offsets + 1, 0, 32, stream));
        p->temporary_bytes = std::max(p->one_sort_bytes, p->lag_sort_bytes);
        iqrm_check(cudaMalloc(&p->temporary, p->temporary_bytes));
        iqrm_check(cudaStreamSynchronize(stream));
        impl_ = p;
    } catch (...) {
        p->release();
        delete p;
        throw;
    }
}

IqrmWorkspace::~IqrmWorkspace() noexcept {
    if (impl_) { impl_->release(); delete impl_; }
}

void IqrmWorkspace::run_stat(const float* stat, const uint8_t* ignore,
                             uint8_t* mask, cudaStream_t stream) {
    auto& p = *impl_;
    p.validate(stream);
    if (!stat || !mask) throw std::invalid_argument("Null IQRM device buffer");
    if (p.lags.empty()) {
        iqrm_check(cudaMemsetAsync(mask, 0, p.nchan, stream));
        return;
    }
    constexpr int tpb = 256;
    const int blocks = (p.nchan + tpb - 1) / tpb;
    const int nlags = int(p.lags.size());
    const dim3 grid(blocks, nlags);
    auto differences_and_limits = [&](bool physical_pairs) {
        lagged_differences<<<grid, tpb, 0, stream>>>(
            stat, ignore, p.device_lags, p.nchan, p.diff, physical_pairs);
        p.sort(nlags);
        lag_thresholds<<<(nlags + tpb - 1) / tpb, tpb, 0, stream>>>(
            p.sorted, p.nchan, nlags, p.cfg.nsigma, p.limits);
    };
    differences_and_limits(false);
    iqrm_check(cudaMemsetAsync(p.cast, 0, p.nchan * sizeof(int), stream));
    count_votes<<<blocks, tpb, 0, stream>>>(p.diff, p.limits, p.device_lags,
                                            p.nchan, nlags, p.flags, p.recv, p.cast);
    votes_to_mask<<<blocks, tpb, 0, stream>>>(p.flags, p.device_lags, p.recv, p.cast,
                                             p.nchan, nlags, mask);
    if (p.cfg.edge_supplement) {
        differences_and_limits(true);
        supplement_band_edges<<<blocks, tpb, 0, stream>>>(p.diff, p.limits,
            p.device_lags, p.nchan, nlags, p.radius, mask);
    }
    iqrm_check(cudaGetLastError());
}

void IqrmWorkspace::run(const float* data, size_t nsamp, uint8_t* mask,
                        cudaStream_t stream) {
    auto& p = *impl_;
    p.validate(stream);
    if (!mask || (!data && nsamp)) throw std::invalid_argument("Null IQRM device buffer");
    if (!nsamp) {
        iqrm_check(cudaMemsetAsync(mask, 0, p.nchan, stream));
        return;
    }
    constexpr int tpb = 256;
    const int blocks = (p.nchan + tpb - 1) / tpb;
    reduce_sum_sumsq_kernel<<<p.nchan, tpb, tpb * 2 * sizeof(double), stream>>>(
        data, p.nchan, nsamp, p.sum, p.sumsq);
    make_stat_from_sums_kernel<<<blocks, tpb, 0, stream>>>(
        p.sum, p.sumsq, nsamp, p.cfg.mode, p.stat, p.nchan);
    run_stat(p.stat, nullptr, mask, stream);
}

void IqrmWorkspace::flag_outliers(const float* stat, const uint8_t* ignore,
                                  double sigma, uint8_t* mask, cudaStream_t stream) {
    auto& p = *impl_;
    p.validate(stream);
    const int blocks = (p.nchan + 255) / 256;
    select_unmasked<<<blocks, 256, 0, stream>>>(stat, ignore, p.nchan, p.diff);
    p.sort(1);
    upper_outlier_limit<<<1, 1, 0, stream>>>(p.sorted, p.nchan, sigma, p.limits);
    flag_upper_outliers<<<blocks, 256, 0, stream>>>(p.diff, p.limits, p.nchan, mask);
    iqrm_check(cudaGetLastError());
}

void IqrmWorkspace::masked_median(const float* stat, const uint8_t* ignore,
                                  float* median, cudaStream_t stream) {
    auto& p = *impl_;
    p.validate(stream);
    select_unmasked<<<(p.nchan + 255) / 256, 256, 0, stream>>>(stat, ignore, p.nchan, p.diff);
    p.sort(1);
    median_result<<<1, 1, 0, stream>>>(p.sorted, p.nchan, median);
    iqrm_check(cudaGetLastError());
}

int run_iqrm_gpu(const float* data, size_t nsamp, int nchan, uint8_t* mask,
                 const IqrmConfig& cfg, cudaStream_t stream) {
    if (nchan <= 0 || !nsamp) return 0;
    IqrmWorkspace workspace(nchan, cfg, stream);
    workspace.run(data, nsamp, mask, stream);
    std::vector<uint8_t> host(nchan);
    iqrm_check(cudaMemcpyAsync(host.data(), mask, nchan, cudaMemcpyDeviceToHost, stream));
    iqrm_check(cudaStreamSynchronize(stream));
    int count = 0;
    for (uint8_t flag : host) count += flag != 0;
    return count;
}
