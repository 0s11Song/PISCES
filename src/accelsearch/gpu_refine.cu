#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
namespace {

#include "refine_fresnel.cuh"

struct Work {
    double r, z;
    int harmonic_count, offset, size, dm_index;
};
struct Output { double r, z; int width; };


constexpr int MaxKernel = 384;
struct ResponseCache {
    float2 values[MaxKernel];
    double frac;
    double z;
    int hw;
};

__device__ float2 interp(const float2 *data, int n, double r, double z, int hw,
                         ResponseCache &cache, int lane)
{
    if (r < 0.0 || r > n - 1.0)
        return make_float2(0.0f, 0.0f);
    int bin = int(r);
    double frac = r - bin;
    double absz = fabs(z);
    if (absz < 1e-4 && frac < 1e-5)
        return data[bin];
    if (absz < 1e-4 && 1.0-frac < 1e-5)
        return data[bin+1];
    if (hw*2 > MaxKernel)
        return make_float2(NAN,NAN);

    if (cache.hw != hw || cache.frac != frac || cache.z != z) {
        if (absz < 1e-4) {
            // Match PRESTO's zero-drift recurrence.
            if (lane == 0) {
                double u = PI * (hw + frac), s = sin(u), c = cos(u), beta = sin(-PI);
                for (int i = 0; i < 2*hw; ++i, u -= PI) {
                    double sinc = u == 0.0 ? 1.0 : s/u;
                    cache.values[i] = make_float2(c*sinc,s*sinc);
                    double t = c;
                    c = -2.0*c - beta*s + c;
                    s = -2.0*s + beta*t + s;
                }
                if (frac < 1e-3) {
                    const double f2 = frac*frac;
                    cache.values[hw] = make_float2(1 - 6.579736267392905746*f2,
                                                  frac*(PI - 10.335425560099940058*f2));
                }
            }
        } else {
            double signz = z < 0 ? -1.0 : 1.0;
            double zd = signz * 1.414213562373095048801688724209698 / sqrt(absz);
            double start = frac - 0.5*z;
            double startfrac = start - trunc(start);
            if (start < 0) startfrac += 1.0;
            for (int i = lane; i < 2*hw; i += 32) {
                double u = (start + hw) - i;
                if (i == hw && startfrac < 1e-3 && absz < 1e-3) {
                    const double zz = z*z, xx = startfrac*startfrac;
                    float re = 1.0 - 0.16449340668482264365*zz;
                    float im = -0.5235987755982988731*z;
                    re = re + startfrac*1.6449340668482264365*z;
                    im = im + startfrac*(PI - 0.5167712780049970029*zz);
                    re = re + xx*(-6.579736267392905746 + 0.9277056288952613070*zz);
                    im = im + xx*(3.1006276680299820175*z);
                    cache.values[i] = make_float2(re, im);
                } else {
                    double y = u*zd, b = y+z*zd;
                    double s1,c1,s2,c2,ss,cc;
                    fresnl(y,&s1,&c1); fresnl(b,&s2,&c2);
                    sincos((PI/z)*u*u,&ss,&cc);
                    double rr = signz*(c2-c1), ri = s1-s2;
                    cache.values[i] = make_float2((rr*cc-ri*ss)*(zd/2.0),
                                                  -(rr*ss+ri*cc)*(zd/2.0));
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            cache.hw = hw; cache.frac = frac; cache.z = z;
        }
        __syncwarp();
    }
    float2 result = make_float2(0.0f,0.0f);
    if (lane == 0) {
        int lo = max(0, hw-bin), hi = min(2*hw, n-bin+hw);
        for (int i = lo; i < hi; ++i) {
            float2 f = data[bin-hw+i], a = cache.values[i];
            result.x += double(f.x)*double(a.x) + f.y*a.y;
            result.y += f.y*double(a.x) - a.y*double(f.x);
        }
    }
    __syncwarp();
    return result;
}

__device__ double power(float2 f) { return double(f.x)*f.x + double(f.y)*f.y; }

/* Use the same response half-width as PRESTO. Return an out-of-range
 * sentinel before converting a nonfinite or excessively large drift. */
__host__ __device__ int response_width(double z, int extra) {
    if (!(0.55*fabs(z) < MaxKernel/2 - extra + 1.0))
        return MaxKernel/2 + 1;
    return extra + int(0.55*fabs(z));
}

__device__ float localpower(const float2 *data, int n, double r, double z,
                            ResponseCache &cache, int lane)
{
    double sum = 0.0;
    int hw = response_width(z,16);
    for (int side = 0; side < 2; ++side) {
        double lo = r+(side ? 5.0 : -15.0), hi = lo+10.0;
        lo = fmin(fmax(lo,0.0),double(n)); hi = fmin(fmax(hi,0.0),double(n));
        for (double f = lo; f < hi; f += 1.0)
            sum += power(interp(data,n,f,z,hw,cache,lane));
    }
    return sum/20.0;
}

template<int Warps>
__device__ double cost(const float2 *data, int n, int count, double2 p, int hw,
                       const float *loc, double *values, ResponseCache &cache,
                       int warp, int lane)
{
    for (int h = warp; h < count; h += Warps) {
        float2 f = interp(data,n,p.x*(h+1),(p.y*4)*(h+1),hw,cache,lane);
        if (lane == 0) values[h] = power(f)/loc[h];
    }
    __syncthreads();
    double sum = 0.0;
    if (threadIdx.x == 0) {
        for (int h = 0; h < count; ++h) sum += values[h];
        values[32] = isfinite(sum) ? -sum : 0.0;
    }
    __syncthreads();
    double c = values[32];
    __syncthreads();
    return c;
}

#include "refine_simplex.cuh"

template<int Warps>
__global__ void refine(const float2 *all_data, const Work *jobs, Output *results)
{
    __shared__ ResponseCache caches[Warps];
    __shared__ float loc[32];
    __shared__ double powers[33];
    int warp = threadIdx.x/32, lane=threadIdx.x%32;
    ResponseCache &cache = caches[warp];
    if (lane==0) cache.hw=0;
    __syncwarp();
    const auto job=jobs[blockIdx.x];
    const float2 *data=all_data+job.offset;
    const int n=job.size, hmax=job.harmonic_count;
    for (int h=warp; h<hmax; h+=Warps) {
        float v = localpower(data,n,job.r*(h+1),job.z*(h+1),cache,lane);
        if(lane==0) loc[h]=v;
    }
    __syncthreads();
    /* All threads take the same fallback branch for invalid noise estimates. */
    for (int h=0; h<hmax; ++h) {
        if (!(loc[h] > 0.0f) || !isfinite(loc[h])) {
            if (threadIdx.x == 0)
                results[blockIdx.x] = {0.0, 0.0, 0};
            return;
        }
    }
    double2 p=make_double2(job.r,job.z/4);
    // PRESTO increases accuracy and recomputes the width between the two fits.
    p=minimize<Warps>(data,n,hmax,p,.4,1e-4,response_width(fabs(job.z*hmax)+4,16),loc,powers,cache,warp,lane);
    int hw=response_width(fabs(p.y*4*hmax)+4,48);
    /* A fitted drift may exceed the seed's response width. Never truncate
     * the high-accuracy response to fit the shared-memory cache. */
    if (!isfinite(p.x) || hw*2 > MaxKernel) {
        if (threadIdx.x == 0)
            results[blockIdx.x] = {0.0, 0.0, 0};
        return;
    }
    p=minimize<Warps>(data,n,hmax,p,.01,1e-7,hw,loc,powers,cache,warp,lane);
    if (threadIdx.x == 0)
        results[blockIdx.x] = {p.x, p.y * 4, hw};
}

}  // namespace

#include "accel_gpu_refine.h"

namespace {

static_assert(sizeof(fcomplex) == sizeof(float2), "FFT elements must contain two floats");
constexpr size_t MaxFftBins = (128u << 20) / sizeof(float2);
/* Distinct coarse drift trials can have the same frequency and harmonic
 * count. Include the fundamental z coordinate in the CPU2 lookup key. */
using Seed = std::tuple<double, double, int>;
using FitBatch = std::map<Seed, Output>;
std::mutex fits_mutex;
std::unordered_map<const fcomplex *, FitBatch> fits;

// Only the list driver submits GPU work. Its CPU2 workers consume fits by FFT.
float2 *device_fft = nullptr;
Work *device_jobs = nullptr;
Output *device_results = nullptr;
size_t fft_capacity = 0;
size_t job_capacity = 0;
size_t result_capacity = 0;
cudaStream_t fit_stream = nullptr;
size_t fitted_count = 0;
std::atomic<size_t> used_count{0};

void check_cuda(cudaError_t status)
{
    if (status != cudaSuccess) {
        std::fprintf(stderr, "ACCEL GPU refinement: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template <class T>
void reserve_device(T **data, size_t &capacity, size_t count, size_t limit)
{
    if (count <= capacity)
        return;
    check_cuda(cudaFree(*data));
    capacity = std::max(count, std::min(limit, capacity * 2));
    check_cuda(cudaMalloc(data, capacity * sizeof(T)));
}

bool eligible_harmonics(int harmonics)
{
    return harmonics == 16 || harmonics == 32;
}

void fit_chunk(const accelobs *series, int first, int last, GSList *const *candidates)
{
    std::vector<Work> jobs;
    std::vector<int> offsets(last - first, -1);
    size_t bins = 0;
    /* The single-DM coarse search has finished all FFT readers before this
     * call. Reuse its immutable device FFT rather than uploading it again. */
    const bool resident = last == first + 1 && series[first].fft_gpu;
    for (int dm = first; dm < last; ++dm) {
        const auto &obs = series[dm];
        if (!obs.use_harmonic_polishing || !obs.fft || obs.numw ||
            obs.numbins <= 0 || obs.numbins > INT_MAX)
            continue;
        for (auto *item = candidates[dm]; item; item = item->next) {
            const auto *candidate = static_cast<const accelcand *>(item->data);
            if (!eligible_harmonics(candidate->numharm) ||
                !std::isfinite(candidate->r) || candidate->w != 0.0 ||
                response_width(fabs(candidate->z * candidate->numharm) + 4, 48) * 2 > MaxKernel)
                continue;
            if (offsets[dm - first] < 0) {
                offsets[dm - first] = static_cast<int>(bins);
                bins += obs.numbins;
            }
            jobs.push_back({candidate->r - obs.lobin, candidate->z, candidate->numharm,
                            offsets[dm - first], static_cast<int>(obs.numbins), dm});
        }
    }
    if (jobs.empty())
        return;

    if (!fit_stream)
        check_cuda(cudaStreamCreateWithFlags(&fit_stream, cudaStreamNonBlocking));
    if (!resident)
        reserve_device(&device_fft, fft_capacity, bins, MaxFftBins);
    reserve_device(&device_jobs, job_capacity, jobs.size(), SIZE_MAX / sizeof(Work));
    reserve_device(&device_results, result_capacity, jobs.size(), SIZE_MAX / sizeof(Output));
    for (int dm = first; dm < last; ++dm) {
        const int offset = offsets[dm - first];
        if (!resident && offset >= 0)
            check_cuda(cudaMemcpyAsync(device_fft + offset, series[dm].fft,
                series[dm].numbins * sizeof(float2), cudaMemcpyHostToDevice, fit_stream));
    }
    check_cuda(cudaMemcpyAsync(device_jobs, jobs.data(), jobs.size() * sizeof(Work),
                              cudaMemcpyHostToDevice, fit_stream));
    const float2 *fft_data = resident ?
        reinterpret_cast<const float2 *>(series[first].fft_gpu) : device_fft;
    /* Longer acceleration responses benefit from more independent harmonic
     * warps. Preserve the original four-warp kernel for zero-drift searches. */
    if (series[first].numz > 1)
        refine<8><<<jobs.size(), 8 * 32, 0, fit_stream>>>(fft_data, device_jobs, device_results);
    else
        refine<4><<<jobs.size(), 4 * 32, 0, fit_stream>>>(fft_data, device_jobs, device_results);
    check_cuda(cudaGetLastError());

    std::vector<Output> results(jobs.size());
    check_cuda(cudaMemcpyAsync(results.data(), device_results, results.size() * sizeof(Output),
                              cudaMemcpyDeviceToHost, fit_stream));
    check_cuda(cudaStreamSynchronize(fit_stream));

    std::vector<FitBatch> by_fft(last - first);
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto &job = jobs[i];
        const auto &result = results[i];
        if (std::isfinite(result.r) && std::isfinite(result.z) &&
            result.width > 0 && result.width * 2 <= MaxKernel) {
            by_fft[job.dm_index - first].emplace(Seed{job.r, job.z, job.harmonic_count}, result);
            ++fitted_count;
        }
    }
    std::lock_guard<std::mutex> lock(fits_mutex);
    for (int dm = first; dm < last; ++dm) {
        auto &batch = by_fft[dm - first];
        if (!batch.empty())
            fits.emplace(series[dm].fft, std::move(batch));
    }
}

bool find_fit(const fcomplex *fft, double r, double z, int harmonics, Output &output)
{
    if (!eligible_harmonics(harmonics) || !std::isfinite(r) || !std::isfinite(z))
        return false;
    std::lock_guard<std::mutex> lock(fits_mutex);
    auto batch = fits.find(fft);
    if (batch == fits.end())
        return false;
    auto fit = batch->second.find({r, z, harmonics});
    if (fit == batch->second.end())
        return false;
    output = fit->second;
    ++used_count;
    return true;
}

}  // namespace

extern "C" int accel_gpu_refine_dm_batch(unsigned long long fft_bytes)
{
    int device;
    cudaDeviceProp properties;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaGetDeviceProperties(&properties, device));
    const int target = properties.major <= 6 ? 32 : 64;
    if (!fft_bytes)
        return target;
    const auto limit = MaxFftBins * sizeof(float2) / fft_bytes;
    return limit < 2 ? 1 : static_cast<int>(std::min<unsigned long long>(target, limit));
}

extern "C" void accel_gpu_refine_prepare(const accelobs *series, int nfiles, GSList *const *candidates)
{
    /* The upload limit does not apply when no FFT allocation is needed. */
    if (nfiles == 1 && series[0].fft_gpu) {
        fit_chunk(series, 0, 1, candidates);
        return;
    }
    // Split long observations into bounded uploads. An FFT larger than the
    // workspace is refined by PRESTO on the CPU.
    int first = 0;
    size_t bins = 0;
    for (int dm = 0; dm < nfiles; ++dm) {
        const size_t count = series[dm].numbins;
        if (count <= MaxFftBins - bins) {
            bins += count;
            continue;
        }
        if (dm > first)
            fit_chunk(series, first, dm, candidates);
        first = count > MaxFftBins ? dm + 1 : dm;
        bins = count > MaxFftBins ? 0 : count;
    }
    if (first < nfiles)
        fit_chunk(series, first, nfiles, candidates);
}

extern "C" void accel_gpu_refine_release_fft(const fcomplex *fft)
{
    std::lock_guard<std::mutex> lock(fits_mutex);
    fits.erase(fft);
}

extern "C" void accel_gpu_refine_finish(void)
{
    if (fit_stream) {
        check_cuda(cudaFree(device_fft));
        check_cuda(cudaFree(device_jobs));
        check_cuda(cudaFree(device_results));
        check_cuda(cudaStreamDestroy(fit_stream));
    }
    std::fprintf(stderr, "[accel_refine] GPU peak fits=%zu used=%zu\n",
                 fitted_count, used_count.load());
}

// Called by PRESTO's existing candidate executor. Keep its power, derivative,
// bounds handling and output formatting on the CPU.
extern "C" void accel_max_rz_arr_harmonics(fcomplex *fft, long n, int harmonics, double r, double z,
                                          double *fit_r, double *fit_z, rderivs *derivs, double *powers)
{
    Output fit;
    if (!find_fit(fft, r, z, harmonics, fit)) {
        max_rz_arr_harmonics(fft, n, harmonics, r, z, fit_r, fit_z, derivs, powers);
        return;
    }

    *fit_r = fit.r;
    *fit_z = fit.z;
    for (int h = 0; h < harmonics; ++h) {
        const double rh = fit.r * (h + 1), zh = fit.z * (h + 1);
        fcomplex peak;
        rz_interp(fft, n, rh, (fit.z / 4 * (h + 1)) * 4, fit.width, &peak);
        powers[h] = double(peak.r) * peak.r + double(peak.i) * peak.i;
        const float local = get_localpower3d(fft, n, rh, zh, 0.0);
        get_derivs3d(fft, n, rh, zh, 0.0, local, &derivs[h]);
    }
}
