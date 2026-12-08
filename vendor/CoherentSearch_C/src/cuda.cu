/*
 * CUDA backend: direct interpolation, cuFFT batched inverse transforms and the
 * exact boxcar matched filter, all on the selected device.
 *
 * The host keeps the same trial grid, chunk boundaries, analytic noise scale,
 * width banks and candidate bookkeeping as the CPU path; the device replaces
 * the three dense kernels (interpolate, inverse FFT, metric).  Candidate
 * frequencies are therefore bit-identical to the CPU path, and S/N values agree
 * to the cuFFT-vs-FFTW rounding (~1e-6 relative in Float32).
 */
#include "coherent_search.h"
#include "cuda.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <memory>
#include <new>
#include <vector>

/* Exceptions are confined to this translation unit; the C ABI reports failure
 * through cs_search_last_error and never throws or terminates the process. */
struct GpuFailure {};

static void gpu_fail(const char *operation, const char *detail, int code, int line)
{
    char message[1024];
    snprintf(message, sizeof(message), "CUDA backend %s failed at cuda.cu:%d: %s (code %d)",
             operation, line, detail, code);
    cs_search_set_error(message);
    throw GpuFailure();
}
static void gpu_cuda_check(cudaError_t status, const char *operation, int line)
{
    if (status != cudaSuccess) gpu_fail(operation, cudaGetErrorString(status), (int)status, line);
}
static void gpu_cufft_check(cufftResult status, const char *operation, int line)
{
    if (status != CUFFT_SUCCESS) gpu_fail(operation, "cuFFT error", (int)status, line);
}
#define CS_CUDA(call) gpu_cuda_check((call), #call, __LINE__)
#define CS_CUFFT(call) gpu_cufft_check((call), #call, __LINE__)
#define CS_HOST(pointer) do { if (!(pointer)) gpu_fail(#pointer, "host allocation failed", -1, __LINE__); } while (0)

template <typename T>
struct CandRec {
    int j;
    int width;
    T m;
};

static int rec_cmp_f(const void *a, const void *b)
{
    const CandRec<float> *x = (const CandRec<float> *)a;
    const CandRec<float> *y = (const CandRec<float> *)b;
    return (x->j > y->j) - (x->j < y->j);
}
static int rec_cmp_d(const void *a, const void *b)
{
    const CandRec<double> *x = (const CandRec<double> *)a;
    const CandRec<double> *y = (const CandRec<double> *)b;
    return (x->j > y->j) - (x->j < y->j);
}

/* ------------------------------------------------------------------ */
/* Device arithmetic helpers (explicit rounding, matching the CPU)     */
/* ------------------------------------------------------------------ */
static __device__ __forceinline__ float cs_dadd(float a, float b) { return __fadd_rn(a, b); }
static __device__ __forceinline__ float cs_dsub(float a, float b) { return __fsub_rn(a, b); }
static __device__ __forceinline__ float cs_dmul(float a, float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ float cs_ddiv(float a, float b) { return __fdiv_rn(a, b); }
static __device__ __forceinline__ double cs_dadd(double a, double b) { return __dadd_rn(a, b); }
static __device__ __forceinline__ double cs_dsub(double a, double b) { return __dsub_rn(a, b); }
static __device__ __forceinline__ double cs_dmul(double a, double b) { return __dmul_rn(a, b); }
static __device__ __forceinline__ double cs_ddiv(double a, double b) { return __ddiv_rn(a, b); }

static __device__ __forceinline__ void store_cplx(float2 *p, float x, float y)
{
    p->x = x; p->y = y;
}

/* Zero only the FT columns that the interpolation pass does not write: the DC
 * column and the harmonics that do not fit in this chunk.  The CPU path does
 * the same (fill_chunk_profiles); this replaces a full (nharms+1)*Nprof
 * memset of the complex spectrum per chunk. */
template <typename OUT>
__global__ void zero_cols_kernel(OUT *__restrict__ ftprofs, int nh1, int n,
                                 const int *__restrict__ cols, int ncols)
{
    const int lanes_per_profile = ncols < 8 ? 1 : 16;
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = thread / lanes_per_profile;
    if (j >= n) return;
    OUT *row = ftprofs + j * (long long)nh1;
    for (int c = threadIdx.x % lanes_per_profile; c < ncols; c += lanes_per_profile) {
        row[cols[c]].x = 0;
        row[cols[c]].y = 0;
    }
}
static __device__ __forceinline__ void store_cplx(double2 *p, float x, float y)
{
    p->x = (double)x; p->y = (double)y;
}

/* ------------------------------------------------------------------ */
/* Interpolation kernel                                               */
/* ------------------------------------------------------------------ */
struct ActiveEntry {
    int h;
    int res0;
    long long qint0;
};

/* Group-specific table addresses depend only on the trial grid, not DM. */
struct InterpGroup {
    long long b0;
    int g, o, nj;
};

template <typename OUT, bool Cached = false>
__global__ void interp_kernel(OUT *__restrict__ ftprofs,
                              const float2 *__restrict__ amps,
                              long long namps, int nh,
                              long long t0, int n,
                              const GpuPlan *__restrict__ plans,
                              const ActiveEntry *__restrict__ entries,
                              long long g0, int ngroups, const InterpGroup *cached = nullptr)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long gi = (long long)blockIdx.x * (blockDim.x >> 5) + warp;
    if (gi >= ngroups) return;
    const int aih = blockIdx.y;
    const ActiveEntry E = entries[aih];
    const int h = E.h;
    const GpuPlan P = plans[h - 1];

    long long b0, o;
    int g, nj;
    if constexpr (Cached) {
        const InterpGroup group = cached[(long long)aih * ngroups + gi];
        b0 = group.b0; g = group.g; o = group.o; nj = group.nj;
    } else {
        const unsigned long long U =
            (unsigned long long)E.res0 +
            (unsigned long long)gi * (unsigned long long)(CS_DIRECT_GROUP_V * P.s);
        const int res = (int)(U % (unsigned long long)P.q);
        const long long qint = E.qint0 +
            (long long)gi * CS_DIRECT_GROUP_V * P.base_adv +
            (long long)(U / (unsigned long long)P.q);
        const int p = P.row[res] - 1;
        const long long base = (long long)P.rfloor0 + qint + (P.carry[p] ? 1 : 0);
        /* Amplitude window start (0-based): floor(r) + 1 - m/2.  The CPU's plane
         * buffer is 1-based internally, hence the 1 rather than 2 here. */
        b0 = base + 1 - P.m / 2;
        g = P.grow[res] - 1;
        o = P.goff[g];
        nj = P.gnj[g];

    }

    float ar = 0.0f, aim = 0.0f;
    { int j; for (j = 0; j < nj; j++) {
        const long long idx = b0 + j;
        float rv = 0.0f, iv = 0.0f;
        if (idx >= 0 && idx < namps) {
            float2 a = amps[idx];
            rv = a.x; iv = a.y;
        }
        const float w = P.gW[o + (long long)j * CS_DIRECT_GROUP_V + lane];
        ar = __fmaf_rn(w, rv, ar);
        aim = __fmaf_rn(w, iv, aim);
    } }
    const float gr = P.gA_re[(long long)g * CS_DIRECT_GROUP_V + lane];
    const float gi_ = P.gA_im[(long long)g * CS_DIRECT_GROUP_V + lane];
    const float xr = __fsub_rn(__fmul_rn(gr, ar), __fmul_rn(gi_, aim));
    const float xi = __fadd_rn(__fmul_rn(gr, aim), __fmul_rn(gi_, ar));

    const long long local = (g0 + gi) * CS_DIRECT_GROUP_V + lane - t0;
    if (local >= 0 && local < n)
        store_cplx(&ftprofs[local * (long long)(nh + 1) + h], xr, xi);
}

struct InterpTile {
    const ActiveEntry *entries;
    const InterpGroup *groups;
    int offset, n, group, ngroups, tile, nactive, first_lane;
};

/* One block interpolates a tile of harmonics for the same 32 trials.
 * Transpose the small tile in shared memory so global stores are contiguous. */
template <int H, bool Batched = false>
__global__ void interp_tiled_kernel(float2 *__restrict__ ftprofs,
    const float2 *__restrict__ amps, long long namps, int nh, long long t0, int n,
    const GpuPlan *__restrict__ plans, const ActiveEntry *__restrict__ entries,
    long long g0, int ngroups, int nactive, const InterpGroup *__restrict__ cached,
    const InterpTile *__restrict__ tiles = nullptr)
{
    int tile = blockIdx.y, group = blockIdx.x;
    if constexpr (Batched) {
        const InterpTile job = tiles[blockIdx.x];
        ftprofs += (long long)job.offset * (nh + 1);
        n = job.n;
        tile = job.tile;
        group = job.group;
        t0 = job.first_lane;
        g0 = 0;
        ngroups = job.ngroups;
        nactive = job.nactive;
        entries = job.entries;
        cached = job.groups;
    }
    __shared__ float2 stage[H][33];
    __shared__ int harmonics[H];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int aih = tile * H + w;
    if (aih < nactive) {
        const int h = entries[aih].h;
        if (lane == 0) harmonics[w] = h;
        const GpuPlan P = plans[h - 1];
        const InterpGroup M = cached[(long long)aih * ngroups + group];
        float ar = 0.0f, ai = 0.0f;
        for (int j = 0; j < M.nj; ++j) {
            const long long idx = M.b0 + j;
            float2 a = make_float2(0, 0);
            if (idx >= 0 && idx < namps) a = amps[idx];
            const float weight = P.gW[(long long)M.o + (long long)j * CS_DIRECT_GROUP_V + lane];
            ar = __fmaf_rn(weight, a.x, ar);
            ai = __fmaf_rn(weight, a.y, ai);
        }
        const float gr = P.gA_re[(long long)M.g * CS_DIRECT_GROUP_V + lane];
        const float gi = P.gA_im[(long long)M.g * CS_DIRECT_GROUP_V + lane];
        stage[w][lane] = make_float2(__fsub_rn(__fmul_rn(gr, ar), __fmul_rn(gi, ai)),
                                    __fadd_rn(__fmul_rn(gr, ai), __fmul_rn(gi, ar)));
    }
    __syncthreads();
    const int slot = threadIdx.x % H, trial = threadIdx.x / H;
    const long long local = (g0 + group) * CS_DIRECT_GROUP_V + trial - t0;
    if (tile * H + slot < nactive && local >= 0 && local < n)
        ftprofs[local * (long long)(nh + 1) + harmonics[slot]] = stage[slot][trial];
}

/* ------------------------------------------------------------------ */
/* Exact per-profile boxcar metric                                    */
/* ------------------------------------------------------------------ */
/* Bands are in increasing spin frequency.  A homogeneous chunk uses
 * only floor[0], including searches with a single S/N threshold. */
struct MetricCut {
    double floor[4];
    int first[3];

    __device__ __forceinline__ bool accepts(int j, double metric) const
    {
        if (j < first[0]) return metric > floor[0];
        if (j < first[1]) return metric > floor[1];
        if (j < first[2]) return metric > floor[2];
        return metric > floor[3];
    }
};

/* Per-decimation parameters for the fused fold+metric kernel.  nk is the
 * folded profile length (2*Hk), woff/soff index the flat width and shape
 * banks, nvalid is the number of trials below the decimated Nyquist. */
struct FoldK {
    int k, nk, nw, wmax;
    int woff, soff;
    int nvalid, slot;
    double invsigma;
    MetricCut cut;
};

template <typename T>
static __device__ __forceinline__ void score_base_prefix(
    const T *ps, int b, long long j, int nbins,
    const int *widths, int nw, T invsigma, const double *shape,
    int *counter, CandRec<T> *records, int cap, const MetricCut &cut)
{
    const int to = nbins * 32;
    T best = (T)(-INFINITY);
    int best_w = 0;
    { int i; for (i = 0; i < nw; i++) {
        const int w = widths[i];
        const T duty = cs_ddiv((T)w, (T)nbins);
        const T invsw = (T)(invsigma * shape[i]);
        T m = cs_dsub(ps[(long long)w * 32 + b], ps[b]);
        { int pp; for (pp = 2; pp <= nbins; pp++) {
            T d = cs_dsub(ps[(long long)(pp + w - 1) * 32 + b],
                       ps[(long long)(pp - 1) * 32 + b]);
            if (d > m) m = d;
        } }
        T prod = cs_dmul(duty, cs_dsub(ps[to + b], ps[b]));
        T cand = cs_dmul(cs_dsub(m, prod), invsw);
        if (cand > best) {
            best = cand;
            best_w = w;
        }
    } }
    if (cut.accepts((int)j, (double)best)) {
        int pos = atomicAdd(counter, 1);
        if (pos < cap) {
            records[pos].j = (int)j;
            records[pos].width = best_w;
            records[pos].m = best;
        }
    }
}

static constexpr int H120_BINS = 240;

// Reuse the latest six prefix sums in registers while writing the prefix.
// Edge is the index in the initial or cyclic tail of the scan; the
// full-width interior is compiled without any edge checks.
template <bool IncludeOne, typename T>
struct RollingWidthScore {
    T p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0;
    T m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY, m4 = -INFINITY, m6 = -INFINITY;

    template <int Edge, bool Tail, int W>
    static __device__ __forceinline__ void extend(T &best, T right, T left)
    {
        if constexpr (Edge == 0 || (Tail ? W > Edge : W <= Edge)) {
            const T v = cs_dsub(right, left);
            if constexpr (!Tail && Edge == W) best = v;
            else if constexpr (std::is_same<T, float>::value)
                best = fmaxf(best, v);
            else if (v > best) best = v;
        }
    }

    template <int Edge = 0, bool Tail = false>
    __device__ __forceinline__ void push(T x)
    {
        if constexpr (IncludeOne) extend<Edge, Tail, 1>(m1, x, p1);
        extend<Edge, Tail, 2>(m2, x, p2);
        extend<Edge, Tail, 3>(m3, x, p3);
        extend<Edge, Tail, 4>(m4, x, p4);
        extend<Edge, Tail, 6>(m6, x, p6);
        p6 = p5; p5 = p4; p4 = p3; p3 = p2; p2 = p1; p1 = x;
    }

    __device__ __forceinline__ T score(int n, T total, double invsigma, const double *shape,
                                      int &best_w)
    {
        T best = -INFINITY;
        constexpr int start = IncludeOne ? 1 : 0;
        T metric;
        if constexpr (IncludeOne) {
            metric = normalized(m1, 1, n, total, invsigma, shape[0]);
            if (metric > best) {
                best = metric;
                best_w = 1;
            }
        }
        metric = normalized(m2, 2, n, total, invsigma, shape[start]);
        if (metric > best) {
            best = metric;
            best_w = 2;
        }
        metric = normalized(m3, 3, n, total, invsigma, shape[start + 1]);
        if (metric > best) {
            best = metric;
            best_w = 3;
        }
        metric = normalized(m4, 4, n, total, invsigma, shape[start + 2]);
        if (metric > best) {
            best = metric;
            best_w = 4;
        }
        metric = normalized(m6, 6, n, total, invsigma, shape[start + 3]);
        if (metric > best) {
            best = metric;
            best_w = 6;
        }
        return best;
    }

    static __device__ __forceinline__ T normalized(T best, int w, int n, T total,
                                                    double invsigma, double shape)
    {
        const T center = cs_dmul(cs_ddiv((T)w, (T)n), total);
        return cs_dmul(cs_dsub(best, center), (T)(invsigma * shape));
    }
};

template <bool IncludeOne, bool Store, typename T, int Stride = 32, bool Preload = false>
__device__ __forceinline__ T rolling_profile_score(const T *profile, T *prefix, int lane, int n,
                                                    double invsigma, const double *shape, int &best_w)
{
    RollingWidthScore<IncludeOne, T> peak;
    T p = 0;
    if constexpr (Store) prefix[lane] = 0;
    auto advance = [&](int i) {
        p = cs_dadd(p, Preload ? prefix[i * Stride + lane] : profile[i - 1]);
        if constexpr (Store) prefix[i * Stride + lane] = p;
        return p;
    };
    peak.template push<1>(advance(1));
    peak.template push<2>(advance(2));
    peak.template push<3>(advance(3));
    peak.template push<4>(advance(4));
    peak.template push<5>(advance(5));
    peak.template push<6>(advance(6));
#pragma unroll 2
    for (int i = 7; i <= n; ++i) {
        p = cs_dadd(p, Preload ? prefix[i * Stride + lane] : profile[i - 1]);
        if constexpr (Store) prefix[i * Stride + lane] = p;
        peak.push(p);
    }
    const T total = p;
    auto wrap = [&](int i) {
        p = cs_dadd(p, profile[i - 1]);
        return p;
    };
    peak.template push<1, true>(wrap(1));
    peak.template push<2, true>(wrap(2));
    peak.template push<3, true>(wrap(3));
    peak.template push<4, true>(wrap(4));
    peak.template push<5, true>(wrap(5));
    return peak.score(n, total, invsigma, shape, best_w);
}

template <int FixedK, typename T, int Stride = 32>
__device__ __forceinline__ T rolling_fold_score(const T *p, int lane, int k, int nk, T origin,
                                                 T invk, double invsigma, const double *shape,
                                                 int &best_w)
{
    RollingWidthScore<false, T> peak;
    T total = 0;
    auto prefix_at = [&](int i) {
        T sum = 0;
        constexpr int unroll_k = FixedK ? FixedK : 4;
#pragma unroll (unroll_k)
        for (int q = 0; q < k; ++q) sum = cs_dadd(sum, p[(i + q * nk) * Stride + lane]);
        return cs_dmul(cs_dsub(sum, origin), invk);
    };
    const T a = prefix_at(1), b = prefix_at(2), c = prefix_at(3);
    const T d = prefix_at(4), e = prefix_at(5), f = prefix_at(6);
    peak.template push<1>(a);
    peak.template push<2>(b);
    peak.template push<3>(c);
    peak.template push<4>(d);
    peak.template push<5>(e);
    peak.template push<6>(f);
    total = f;
#pragma unroll 2
    for (int i = 7; i <= nk; ++i) {
        total = prefix_at(i);
        peak.push(total);
    }
    peak.template push<1, true>(cs_dadd(total, a));
    peak.template push<2, true>(cs_dadd(total, b));
    peak.template push<3, true>(cs_dadd(total, c));
    peak.template push<4, true>(cs_dadd(total, d));
    peak.template push<5, true>(cs_dadd(total, e));
    return peak.score(nk, total, invsigma, shape, best_w);
}

template <typename T>
static __device__ __forceinline__ void emit_metric(
    int j, int width, T metric, int *counter, CandRec<T> *records, int cap, const MetricCut &cut)
{
    if (cut.accepts(j, (double)metric)) {
        const int pos = atomicAdd(counter, 1);
        if (pos < cap) {
            records[pos].j = j;
            records[pos].width = width;
            records[pos].m = metric;
        }
    }
}

/* A compile-time k gives ptxas constant strides and loop lengths for the common
 * H=120 folds. FixedK=0 handles every other fold with the descriptor's shape. */
template <int FixedK, bool Rolling, typename T, int Stride = 32>
static __device__ __forceinline__ void score_folded_profile(
    const FoldK &fold, const T *ps, T *pf, int lane, int j, const int *widths,
    const double *shapes, int *counters, CandRec<T> *records, int capacity)
{
    const int k = FixedK ? FixedK : fold.k;
    const int nk = FixedK ? H120_BINS / k : fold.nk;
    constexpr int unroll_k = FixedK ? FixedK : 4;
    const T invk = (T)(1.0 / (double)k);
    T origin = (T)0;
#pragma unroll (unroll_k)
    for (int q = 0; q < k; q++)
        origin = cs_dadd(origin, ps[(q * nk) * Stride + lane]);
    int best_w = 0;
    if constexpr (Rolling) {
        const T best = rolling_fold_score<FixedK, T, Stride>(ps, lane, k, nk, origin, invk,
                                                 fold.invsigma, shapes + fold.soff, best_w);
        emit_metric(j, best_w, best, counters + fold.slot,
                    records + (long long)fold.slot * capacity, capacity, fold.cut);
        return;
    }
    pf[lane] = (T)0;
#pragma unroll 1
    for (int m = 1; m <= nk; m++) {
        T sum = (T)0;
#pragma unroll (unroll_k)
        for (int q = 0; q < k; q++)
            sum = cs_dadd(sum, ps[(m + q * nk) * Stride + lane]);
        pf[m * Stride + lane] = cs_dmul(cs_dsub(sum, origin), invk);
    }
    const T total = pf[nk * Stride + lane];
    for (int u = 1; u <= fold.wmax; u++)
        pf[(nk + u) * Stride + lane] = cs_dadd(total, pf[u * Stride + lane]);

    T best = (T)(-INFINITY);
    for (int i = 0; i < fold.nw; i++) {
        const int w = widths[fold.woff + i];
        const T duty = cs_ddiv((T)w, (T)nk);
        const T invsw = (T)(fold.invsigma * shapes[fold.soff + i]);
        T peak = cs_dsub(pf[w * Stride + lane], pf[lane]);
#pragma unroll 4
        for (int phase = 1; phase < nk; phase++) {
            const T value = cs_dsub(pf[(phase + w) * Stride + lane], pf[phase * Stride + lane]);
            if (value > peak) peak = value;
        }
        const T metric = cs_dmul(cs_dsub(peak, cs_dmul(duty, total)), invsw);
        if (metric > best) {
            best = metric;
            best_w = w;
        }
    }
    emit_metric(j, best_w, best, counters + fold.slot,
                records + (long long)fold.slot * capacity, capacity, fold.cut);
}

/* Fold + boxcar metric in one pass.
 *
 * For k | nharms the c2r of the strided harmonic stack is exactly the k-fold
 * average of the full-resolution profile, so the folded prefix sums follow
 * from the base prefix sums already in shared memory:
 *     pf[m] = (1/k) * sum_{q<k} (P[m + q*nk] - P[q*nk])
 * and the cyclic tail is pf[nk+u] = pf[nk] + pf[u].  Nothing is written to
 * global memory: the decimated profile never materialises.  The scan below is
 * arithmetic-for-arithmetic the same as metric_kernel's. */
template <typename T, bool H120, bool Rolling = false>
__global__ void fold_metric_kernel(const T *__restrict__ profs, int nbins, int n,
                                   const FoldK *__restrict__ dk, int ndk,
                                   const int *__restrict__ widths,
                                   const double *__restrict__ shapes,
                                   const int *__restrict__ base_widths, int base_nw, int base_wmax,
                                   T base_invsigma, const double *__restrict__ base_shape,
                                   int *__restrict__ counters,
                                   CandRec<T> *__restrict__ records, int rstride,
                                   MetricCut base_cut)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T *ps = reinterpret_cast<T *>(smem_raw);
    T *pf = ps + (size_t)(nbins + 1) * 32;
    const int b = threadIdx.x;
    const long long j = (long long)blockIdx.x * blockDim.x + b;
    if (j >= n) return;

    const T *col = profs + j * (long long)nbins;
    if constexpr (Rolling) {
        int best_w = 0;
        const T best = rolling_profile_score<true, true>(
            col, ps, b, H120_BINS, base_invsigma, base_shape, best_w);
        emit_metric((int)j, best_w, best, counters, records, rstride, base_cut);
    } else {
        T p = (T)0;
        ps[b] = (T)0;
        { int i; for (i = 1; i <= nbins; i++) {
            p = cs_dadd(p, col[i - 1]);
            ps[(long long)i * 32 + b] = p;
        } }

        if (base_nw > 0) {
            /* The folded scratch space is free until the base score is complete. */
            for (int u = 1; u <= base_wmax; u++) {
                p = cs_dadd(p, col[u - 1]);
                ps[(long long)(nbins + u) * 32 + b] = p;
            }
            score_base_prefix(ps, b, j, nbins, base_widths, base_nw, base_invsigma,
                              base_shape, counters, records, rstride, base_cut);
        }
    }

    for (int t = 0; t < ndk; t++) {
        const FoldK fold = dk[t];
        if (j >= fold.nvalid) continue;
        if constexpr (H120) {
            switch (fold.k) {
            case 2: score_folded_profile<2, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 3: score_folded_profile<3, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 4: score_folded_profile<4, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 5: score_folded_profile<5, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 6: score_folded_profile<6, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 8: score_folded_profile<8, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 10: score_folded_profile<10, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            case 12: score_folded_profile<12, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride); continue;
            }
        }
        score_folded_profile<0, Rolling>(fold, ps, pf, b, (int)j, widths, shapes, counters, records, rstride);
    }
}

/* The serial prefix is shared; independent harmonic branches can score it
 * concurrently without changing the arithmetic or the tie-breaking order. */
template <int Warps, bool Preload = false>
__global__ void fold_metric_branch_kernel(const float *__restrict__ profs, int n,
    const FoldK *__restrict__ dk, int ndk, const int *__restrict__ widths,
    const double *__restrict__ shapes, float base_invsigma,
    const double *__restrict__ base_shape, int *__restrict__ counters,
    CandRec<float> *__restrict__ records, int rstride, MetricCut base_cut)
{
    extern __shared__ float ps[];
    const int b = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int j = blockIdx.x * 32 + b;
    constexpr int Stride = Preload ? 33 : 32;
    if constexpr (Preload) {
        // Cooperative coalesced reads, pad the prefix rows to avoid bank conflicts.
        const int first = blockIdx.x * 32;
        for (int i = threadIdx.x; i < 32 * H120_BINS; i += Warps * 32) {
            const int row = i / H120_BINS, phase = i % H120_BINS;
            if (first + row < n)
                ps[(phase + 1) * Stride + row] = profs[(long long)first * H120_BINS + i];
        }
        __syncthreads();
    }
    if (warp == 0 && j < n) {
        int best_w = 0;
        const float best = rolling_profile_score<true, true, float, Stride, Preload>(
            profs + (long long)j * H120_BINS, ps, b, H120_BINS,
            base_invsigma, base_shape, best_w);
        emit_metric(j, best_w, best, counters, records, rstride, base_cut);
    }
    __syncthreads();
    if (j >= n) return;
    for (int t = warp; t < ndk; t += Warps) {
        const FoldK f = dk[t];
        if (j >= f.nvalid) continue;
        switch (f.k) {
        case 2: score_folded_profile<2, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 3: score_folded_profile<3, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 4: score_folded_profile<4, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 5: score_folded_profile<5, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 6: score_folded_profile<6, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 8: score_folded_profile<8, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 10: score_folded_profile<10, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        case 12: score_folded_profile<12, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes, counters, records, rstride); continue;
        }
        score_folded_profile<0, true, float, Stride>(f, ps, nullptr, b, j, widths, shapes,
            counters, records, rstride);
    }
}

/* One warp scans the phases of one H=120 profile. Stage coalesced reads,
 * then compute the serial FP32 prefix in order, including its cyclic tail.
 * Invalid rows in a partial block still participate in both barriers. */
static constexpr int H120_WARPS = 8;
__global__ void metric_h120_phase_kernel(const float *__restrict__ profs, int n,
    const int *widths, int nw, int wmax, float invsigma, const double *shapes,
    int *counter, CandRec<float> *records, int cap, MetricCut cut)
{
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int first = blockIdx.x * H120_WARPS;
    const int j = first + warp;
    /* An odd pitch gives the threads computing serial prefixes different banks. */
    const int pitch = (H120_BINS + wmax + 1) | 1;
    extern __shared__ float stage[];
    float *p = stage + warp * pitch;
    if (j < n) {
        const float *x = profs + (long long)j * H120_BINS;
        for (int i = lane; i < H120_BINS + wmax; i += 32)
            p[i + 1] = x[i >= H120_BINS ? i - H120_BINS : i];
    }
    __syncthreads();
    if (tid < H120_WARPS && first + tid < n) {
        float *prefix = stage + tid * pitch;
        float acc = 0.0f;
        prefix[0] = acc;
        for (int i = 1; i <= H120_BINS + wmax; i++) {
            acc = cs_dadd(acc, prefix[i]);
            prefix[i] = acc;
        }
    }
    __syncthreads();
    if (j >= n) return;

    float best = -INFINITY;
    int best_w = 0;
    for (int i = 0; i < nw; i++) {
        const int w = widths[i];
        float peak = cs_dsub(p[w], p[0]);
        for (int phase = 1 + lane; phase < H120_BINS; phase += 32) {
            const float value = cs_dsub(p[phase + w], p[phase]);
            if (value > peak) peak = value;
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const float other = __shfl_down_sync(0xffffffff, peak, delta);
            if (other > peak) peak = other;
        }
        if (lane == 0) {
            const float duty = cs_ddiv((float)w, (float)H120_BINS);
            const float invsw = (float)(invsigma * shapes[i]);
            const float prod = cs_dmul(duty, cs_dsub(p[H120_BINS], p[0]));
            const float metric = cs_dmul(cs_dsub(peak, prod), invsw);
            if (metric > best) {
                best = metric;
                best_w = w;
            }
        }
    }
    if (lane == 0)
        emit_metric(j, best_w, best, counter, records, cap, cut);
}

template <typename T, bool Rolling = false>
__global__ void metric_kernel(const T *__restrict__ profs, int nbins, int n,
                              const int *__restrict__ widths, int nw, int wmax,
                              T invsigma, const double *__restrict__ shape,
                              int *__restrict__ counter,
                              CandRec<T> *__restrict__ records, int cap,
                              MetricCut cut)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    T *ps = reinterpret_cast<T *>(smem_raw);
    const int b = threadIdx.x;
    const long long j = (long long)blockIdx.x * blockDim.x + b;
    if (j >= n) return;

    const T *col = profs + j * (long long)nbins;
    if constexpr (Rolling) {
        int best_w = 0;
        const T best = rolling_profile_score<false, false>(
            col, ps, b, nbins, invsigma, shape, best_w);
        emit_metric((int)j, best_w, best, counter, records, cap, cut);
        return;
    }
    T p = (T)0;
    ps[b] = (T)0;
    { int i; for (i = 1; i <= nbins + wmax; i++) {
        int idx = (i > nbins ? i - nbins : i) - 1;
        p = cs_dadd(p, col[idx]);
        ps[(long long)i * 32 + b] = p;
    } }

    score_base_prefix(ps, b, j, nbins, widths, nw, invsigma, shape,
                      counter, records, cap, cut);
}

/* ------------------------------------------------------------------ */
/* Context                                                            */
/* ------------------------------------------------------------------ */
/* Per-stream state: three streams execute consecutive chunks so host
 * submission and candidate readback can overlap other chunks' kernels.
 * Everything a chunk writes (spectrum, profiles, records, counts and upload
 * staging) has a separate buffer per stream; read-only tables
 * (amplitudes, widths, plan arena) are shared. */
#define CS_GPU_NST 3
static constexpr int TailLevels = 5;
struct GpuDecim {
    int k, Hk, nbins, nw, wmax;
    int shapeH[CS_GPU_NST];
    int fold;      /* 1: metrics come from fold_metric_kernel (no cuFFT) */
    int slot;      /* count/record slot (decim index + 1) */
    int woff;      /* offset into the flat fold width bank */
    int soff;      /* offset into the flat fold shape bank */
    int *d_widths;
    int *h_widths;
    double *d_shape[CS_GPU_NST];
    void *d_dprofs[CS_GPU_NST];
    cufftHandle plan[CS_GPU_NST];
    cufftHandle tail_plan[CS_GPU_NST][TailLevels];
};

struct GpuCtx {
    int device;
    int is_f64;
    int nh, Nprof, nbins, ndecim;
    cudaStream_t st[CS_GPU_NST];
    cudaEvent_t ev[CS_GPU_NST];
    void *d_ftprofs[CS_GPU_NST];
    void *d_profs[CS_GPU_NST];
    void *d_amps;
    long long namps;

    GpuPlan *h_plans;
    GpuPlan *d_plans;
    void *d_plans_arena;
    ActiveEntry *h_entries[CS_GPU_NST];
    ActiveEntry *d_entries[CS_GPU_NST];

    cufftHandle tail_base[CS_GPU_NST][TailLevels];
    cufftHandle plan_base[CS_GPU_NST];   /* one plan per stream: a cuFFT
                                           * plan's work area is shared state,
                                           * so concurrent executions of one
                                           * plan on different streams would
                                           * race inside it */
    double *d_shape_base[CS_GPU_NST];
    int *d_widths_base;
    int *h_widths_base;
    int nw_base, wmax_base;
    int base_shapeH[CS_GPU_NST];
    double *h_shape_base;   /* per-stream staging lives in h_shapes[s] */

    GpuDecim *decims;

    int *d_counts[CS_GPU_NST];   /* one per slot: base + each decimation */
    int *h_counts[CS_GPU_NST];   /* pinned */
    void *d_records[CS_GPU_NST]; /* mapped device view of h_records */
    void *h_records[CS_GPU_NST]; /* pinned, mapped: (1+ndecim) * Nprof * rec */
    size_t rec_size;

    uint8_t *h_filled;
    uint8_t *h_filled_prev;     /* last region's filled pattern */
    int region_valid;           /* h_filled_prev holds a region */
    double sig_base_r;          /* analytic sigmas for the current region */
    int nfd_base_r;
    double *sig_decim_r;
    int *nfd_decim_r;
    int *h_zerocols[CS_GPU_NST]; /* pinned staging: FT columns to zero */
    int *d_zerocols[CS_GPU_NST];
    double *h_shapes[CS_GPU_NST]; /* shape staging, one per stream */
    int max_nw;

    /* fused fold+metric path (f32 only; skipped when shared memory is short) */
    int nfold;
    bool rolling_width;
    FoldK *h_fold[CS_GPU_NST];       /* per-chunk work list, ndec entries */
    FoldK *d_fold[CS_GPU_NST];
    double *h_fshape[CS_GPU_NST];    /* packed shapes for the fold decims */
    double *d_fshape[CS_GPU_NST];
    int fshape_gen[CS_GPU_NST];      /* generation of d_fshape[s] contents */
    int *h_foldw;        /* packed width banks for the fold decimations */
    int *d_foldw;
    int fshape_n;
    size_t fold_shared;  /* dynamic shared bytes for fold_metric_kernel */
};

struct BatchRange {
    int first, last, rows;
    size_t tile_start, tile_count;
};

struct CraftsChunkCache {
    std::vector<int> active;
    std::vector<uint8_t> filled;
    std::vector<double> shapes;
    ActiveEntry *entries = nullptr;
    int *zero_cols = nullptr;
    InterpGroup *interp = nullptr;
    std::vector<size_t> interp_offsets;
    std::vector<BatchRange> batches;
    InterpTile *tiles = nullptr;
    double *device_shapes = nullptr;
    int max_regions = 0;
    int *device_counts[CS_GPU_NST] = {};
    int *host_counts[CS_GPU_NST] = {};
    FoldK *host_folds[CS_GPU_NST] = {};

    ~CraftsChunkCache() {
        if (tiles) cudaFree(tiles);
        if (device_shapes) cudaFree(device_shapes);
        for (int s = 0; s < CS_GPU_NST; ++s) {
            if (device_counts[s]) cudaFree(device_counts[s]);
            if (host_counts[s]) cudaFreeHost(host_counts[s]);
            if (host_folds[s]) cudaFreeHost(host_folds[s]);
        }
        if (entries) cudaFree(entries);
        if (zero_cols) cudaFree(zero_cols);
        if (interp) cudaFree(interp);
    }
};

struct GpuSession {
    CraftsChunkCache *crafts_cache;
    GpuCtx ctx;
    const SearchParams *p;
    int device;
    int interp_mode, branch_warps;
    bool preload_score, merge_chunks;
    int Nprof;
    int ndec;
    long long total, nchunks;
    long long N, namps;
    double T, r_lo, lodr, nyq;
    long long *cstarts;
    DirectPlanSet host_plans;   /* shallow copy; owned by the plan cache */
};

template <typename T>
static T *upload_array(const T *src, size_t n)
{
    if (!src || n == 0) return NULL;
    T *d = NULL;
    try {
    CS_CUDA(cudaMalloc((void **)&d, n * sizeof(T)));
    CS_CUDA(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
    } catch (...) { cudaFree(d); throw; }
}

/* Upload every harmonic's plan tables as one packed device arena (two
 * cudaMallocs and two memcpys instead of ~11 per harmonic).  The device
 * pointers stored in the returned host-side GpuPlan array are interior
 * offsets into that arena. */
static GpuPlan *upload_plans(const DirectPlanSet *dplans, GpuPlan **out_dev,
                             void **out_arena)
{
    const int nh = dplans->n;
    GpuPlan *h = (GpuPlan *)calloc((size_t)nh, sizeof(GpuPlan));
    CS_HOST(h);
    char *stage = NULL;
    void *arena = NULL;
    GpuPlan *d = NULL;
    try {
    const size_t AL = 256;
    size_t nfields[nh][11];   /* padded field sizes */
    size_t rfields[nh][11];   /* raw field sizes (valid bytes to copy) */
    size_t total = 0;
    { int i; for (i = 0; i < nh; i++) {
        const DirectPlan *sp = &dplans->plans[i];
        size_t gw_n = (size_t)(sp->ngrp > 0 ? sp->goff[sp->ngrp] : 0);
        size_t fl[11] = {
            (size_t)sp->q * sizeof(int32_t),
            (size_t)sp->m * (size_t)sp->P * sizeof(float),
            (size_t)sp->P * sizeof(float),
            (size_t)sp->P * sizeof(float),
            (size_t)sp->P,
            (size_t)sp->q * sizeof(int32_t),
            (size_t)(sp->ngrp + 1) * sizeof(int32_t),
            (size_t)sp->ngrp * sizeof(int32_t),
            gw_n * sizeof(float),
            (size_t)CS_DIRECT_GROUP_V * (size_t)sp->ngrp * sizeof(float),
            (size_t)CS_DIRECT_GROUP_V * (size_t)sp->ngrp * sizeof(float),
        };
        { int f; for (f = 0; f < 11; f++) {
            rfields[i][f] = fl[f];
            nfields[i][f] = fl[f] ? (fl[f] + AL - 1) / AL * AL : 0;
            total += nfields[i][f];
        } }
    } }
    stage = total ? (char *)malloc(total) : NULL;
    if (total) CS_HOST(stage);
    if (total) CS_CUDA(cudaMalloc(&arena, total));

    size_t off = 0;
    { int i; for (i = 0; i < nh; i++) {
        const DirectPlan *sp = &dplans->plans[i];
        GpuPlan *g = &h[i];
        const void *src[11] = {
            sp->row, sp->W, sp->A_re, sp->A_im, sp->carry, sp->grow,
            sp->goff, sp->gnj, sp->gW, sp->gA_re, sp->gA_im,
        };
        void *dst[11];
        { int f; for (f = 0; f < 11; f++) {
            dst[f] = nfields[i][f] ? (char *)arena + off : NULL;
            if (rfields[i][f]) memcpy((char *)stage + off, src[f], rfields[i][f]);
            off += nfields[i][f];
        } }
        g->h = sp->h; g->m = sp->m; g->q = sp->q; g->s = sp->s;
        g->base_adv = sp->base_adv; g->pnum = sp->pnum;
        g->rfloor0 = sp->rfloor0; g->P = sp->P;
        g->row = (int *)dst[0];
        g->W = (float *)dst[1];
        g->A_re = (float *)dst[2];
        g->A_im = (float *)dst[3];
        g->carry = (uint8_t *)dst[4];
        g->ngrp = sp->ngrp;
        g->grow = (int32_t *)dst[5];
        g->goff = (int32_t *)dst[6];
        g->gnj = (int32_t *)dst[7];
        g->gW = (float *)dst[8];
        g->gA_re = (float *)dst[9];
        g->gA_im = (float *)dst[10];
    } }
    if (total)
        CS_CUDA(cudaMemcpy(arena, stage, total, cudaMemcpyHostToDevice));
    free(stage);
    stage = NULL;
    CS_CUDA(cudaMalloc((void **)&d, (size_t)nh * sizeof(GpuPlan)));
    CS_CUDA(cudaMemcpy(d, h, (size_t)nh * sizeof(GpuPlan),
                          cudaMemcpyHostToDevice));
    *out_dev = d;
    *out_arena = arena;
    return h;
    } catch (...) {
        free(stage); cudaFree(arena); cudaFree(d); free(h); throw;
    }
}

/* ------------------------------------------------------------------ */
/* Availability                                                       */
/* ------------------------------------------------------------------ */
static cudaError_t select_device_if_needed(int device)
{
    int current = -1;
    cudaError_t e = cudaGetDevice(&current);
    if (e == cudaSuccess && current == device) return cudaSuccess;
    return cudaSetDevice(device);
}

extern "C" int cs_gpu_available(int device, char *errbuf, size_t errlen)
{
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver) {
        if (errbuf) snprintf(errbuf, errlen, "no CUDA device available (%s)",
                             cudaGetErrorString(e));
        return -1;
    }
    if (e != cudaSuccess) {
        if (errbuf) snprintf(errbuf, errlen, "cudaGetDeviceCount failed: %s",
                             cudaGetErrorString(e));
        return -1;
    }
    if (count <= 0) {
        if (errbuf) snprintf(errbuf, errlen, "no CUDA devices found");
        return -1;
    }
    if (device < 0 || device >= count) {
        if (errbuf) snprintf(errbuf, errlen,
                             "CUDA device %d requested but %d device(s) present",
                             device, count);
        return -1;
    }
    e = select_device_if_needed(device);
    if (e != cudaSuccess) {
        if (errbuf) snprintf(errbuf, errlen, "cannot select CUDA device %d: %s",
                             device, cudaGetErrorString(e));
        return -1;
    }
    cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) {
        if (errbuf) snprintf(errbuf, errlen, "cudaGetDeviceProperties failed: %s",
                             cudaGetErrorString(e));
        return -1;
    }
    if (errbuf) snprintf(errbuf, errlen, "%s (device %d, cc %d.%d)",
                         prop.name, device, prop.major, prop.minor);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Metric launch                                                      */
/* ------------------------------------------------------------------ */
// Reuse smaller plans for partial chunks and clipped decimation branches.
// Only the first n outputs of a rounded-up batch are scored.
static cufftHandle plan_batch(cufftHandle full, cufftHandle (&tails)[TailLevels],
                             int n, int maximum, int bins, int stride,
                             int input_pitch, cufftType type, cudaStream_t stream)
{
    int level = 0;
    int size = 256;
    for (; level < TailLevels && size < n; ++level) size *= 2;
    if (level == TailLevels || size >= maximum) return full;
    if (!tails[level]) {
        const int in_count = bins / 2 + 1;
        int inembed = in_count, outembed = bins;
        CS_CUFFT(cufftPlanMany(&tails[level], 1, &bins, &inembed, stride, input_pitch,
                               &outembed, 1, bins, type, size));
        CS_CUFFT(cufftSetStream(tails[level], stream));
    }
    return tails[level];
}

static void destroy_tails(cufftHandle (&tails)[TailLevels])
{
    for (cufftHandle plan : tails)
        if (plan) cufftDestroy(plan);
}

template <typename T>
static void launch_metric(GpuCtx *ctx, int s, int slot, int nbins, int n,
                          int *d_widths, int nw, int wmax, T invsigma,
                          const double *d_shape, const MetricCut &cut,
                          int row_offset = 0, int *counts = nullptr)
{
    if (n <= 0) return;
    const T *profs = (T *)ctx->d_profs[s];
    if (slot != 0) profs = (const T *)ctx->decims[slot - 1].d_dprofs[s];
    profs += (size_t)row_offset * nbins;
    int *counter = (counts ? counts : ctx->d_counts[s]) + slot;
    CandRec<T> *rec = (CandRec<T> *)ctx->d_records[s] +
                      (size_t)slot * ctx->Nprof + row_offset;
    if constexpr (std::is_same<T, float>::value) {
        if (slot == 0 && nbins == H120_BINS) {
            const size_t shared = (size_t)H120_WARPS * ((nbins + wmax + 1) | 1) * sizeof(float);
            const int blocks = (n + H120_WARPS - 1) / H120_WARPS;
            metric_h120_phase_kernel<<<blocks, H120_WARPS * 32, shared, ctx->st[s]>>>(
                profs, n, d_widths, nw, wmax, invsigma, d_shape, counter, rec, ctx->Nprof, cut);
            return;
        }
    }
    const size_t shmem = (size_t)(nbins + wmax + 1) * 32 * sizeof(T);
    const int grid = (n + 31) / 32;
    const bool rolling = slot != 0 && ctx->rolling_width;
    auto kernel = rolling ? metric_kernel<T, true> : metric_kernel<T>;
    kernel<<<grid, 32, rolling ? 0 : shmem, ctx->st[s]>>>(
        profs, nbins, n, d_widths, nw, wmax, invsigma, d_shape,
        counter, rec, ctx->Nprof, cut);
}

/* ------------------------------------------------------------------ */
/* Search region                                                      */
/* ------------------------------------------------------------------ */
// Identify harmonic availability once per chunk. The stream and cached paths
// use the same interval endpoints and the same group origin for interpolation.
static int chunk_harmonics(const DirectPlanSet &plans, const FFTFile *ft,
                           const SearchParams *p, long long first, long long last,
                           uint8_t *filled, ActiveEntry *entries, int *zero_cols)
{
    const long long group_start = first / CS_DIRECT_GROUP_V * CS_DIRECT_GROUP_V;
    int active = 0, nz = 0;
    zero_cols[nz++] = 0;
    for (int h = 1; h <= plans.n; ++h) {
        const DirectPlan *plan = &plans.plans[h - 1];
        filled[h - 1] = cs_harmonic_fits(plan, ft, p, first) &&
                        cs_harmonic_fits(plan, ft, p, last);
        if (filled[h - 1]) {
            ActiveEntry &entry = entries[active++];
            entry.h = h;
            cs_chunk_state(plan, group_start, &entry.res0, &entry.qint0);
        } else {
            zero_cols[nz++] = h;
        }
    }
    return active;
}

static CraftsChunkCache *build_crafts_chunk_cache(const GpuSession &session, const FFTFile *ft)
{
    const GpuCtx &ctx = session.ctx;
    const char *opt = getenv("COH_CRAFTS_CHUNK_CACHE");
    if (!opt || strcmp(opt, "1") || ctx.is_f64 || ctx.nh != 120 ||
        session.nchunks < 1 || session.nchunks > 1024) return nullptr;

    const size_t chunks = (size_t)session.nchunks;
    const size_t branches = (size_t)session.ndec + 1;
    const size_t shape_stride = branches * ctx.max_nw;
    // Includes the retained device metadata and its temporary host staging.
    const size_t bytes_per_chunk = sizeof(int) + ctx.nh * sizeof(uint8_t) +
        shape_stride * sizeof(double) + 2 * (ctx.nh * sizeof(ActiveEntry) +
                                             (ctx.nh + 1) * sizeof(int));
    if (bytes_per_chunk > 32 * 1024 * 1024 / chunks) return nullptr;

    try {
        std::unique_ptr<CraftsChunkCache> cache(new CraftsChunkCache);
        cache->active.resize(chunks);
        cache->filled.resize(chunks * ctx.nh);
        cache->shapes.resize(chunks * shape_stride);
        std::vector<ActiveEntry> entries(chunks * ctx.nh);
        std::vector<int> zero_cols(chunks * (ctx.nh + 1));
        for (size_t c = 0; c < chunks; ++c) {
            const long long last = (c + 1 < chunks ? session.cstarts[c + 1] : session.total) - 1;
            uint8_t *filled = cache->filled.data() + c * ctx.nh;
            cache->active[c] = chunk_harmonics(session.host_plans, ft, session.p,
                session.cstarts[c], last, filled, entries.data() + c * ctx.nh,
                zero_cols.data() + c * (ctx.nh + 1));
            double *shape = cache->shapes.data() + c * shape_stride;
            boxcar_shape(shape, ctx.nbins, ctx.h_widths_base, ctx.nw_base, filled, 1, ctx.nh);
            for (int d = 0; d < session.ndec; ++d) {
                const GpuDecim &dd = ctx.decims[d];
                boxcar_shape(shape + (d + 1) * ctx.max_nw, dd.nbins, dd.h_widths, dd.nw,
                             filled, dd.k, dd.Hk);
            }
        }
        cudaError_t alloc = cudaMalloc((void **)&cache->entries, entries.size() * sizeof(ActiveEntry));
        if (alloc == cudaSuccess)
            alloc = cudaMalloc((void **)&cache->zero_cols, zero_cols.size() * sizeof(int));
        if (alloc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;
        }
        CS_CUDA(alloc);
        CS_CUDA(cudaMemcpy(cache->entries, entries.data(), entries.size() * sizeof(ActiveEntry),
                           cudaMemcpyHostToDevice));
        CS_CUDA(cudaMemcpy(cache->zero_cols, zero_cols.data(), zero_cols.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
        /* The immutable plan already owns every weight/rotation coefficient.
         * Cache only the remaining group-specific address calculations. */
        if (session.interp_mode != 0) {
            cache->interp_offsets.resize(chunks + 1);
            for (size_t c = 0; c < chunks; ++c) {
                const long long first = session.cstarts[c];
                const long long end = c + 1 < chunks ? session.cstarts[c + 1] : session.total;
                const size_t groups = (end - 1) / CS_DIRECT_GROUP_V - first / CS_DIRECT_GROUP_V + 1;
                cache->interp_offsets[c + 1] = cache->interp_offsets[c] + groups * cache->active[c];
            }
            const size_t count = cache->interp_offsets.back();
            if (count && count <= 32 * 1024 * 1024 / sizeof(InterpGroup)) {
                std::vector<InterpGroup> metadata(count);
                for (size_t c = 0; c < chunks; ++c) {
                    const long long first = session.cstarts[c];
                    const long long end = c + 1 < chunks ? session.cstarts[c + 1] : session.total;
                    const size_t groups = (end - 1) / CS_DIRECT_GROUP_V - first / CS_DIRECT_GROUP_V + 1;
                    for (int a = 0; a < cache->active[c]; ++a) {
                        const ActiveEntry E = entries[c * ctx.nh + a];
                        const DirectPlan &P = session.host_plans.plans[E.h - 1];
                        for (size_t gi = 0; gi < groups; ++gi) {
                            const unsigned long long U = (unsigned long long)E.res0 +
                                gi * (unsigned long long)(CS_DIRECT_GROUP_V * P.s);
                            const int res = U % (unsigned long long)P.q;
                            const long long qint = E.qint0 +
                                (long long)gi * CS_DIRECT_GROUP_V * P.base_adv +
                                (long long)(U / (unsigned long long)P.q);
                            const int p = P.row[res] - 1, g = P.grow[res] - 1;
                            const long long b0 = (long long)P.rfloor0 + qint +
                                (P.carry[p] ? 1 : 0) + 1 - P.m / 2;
                            metadata[cache->interp_offsets[c] + a * groups + gi] =
                                {b0, g, P.goff[g], P.gnj[g]};
                        }
                    }
                }
                cudaError_t alloc = cudaMalloc((void **)&cache->interp, count * sizeof(InterpGroup));
                if (alloc == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                } else {
                    CS_CUDA(alloc);
                    CS_CUDA(cudaMemcpy(cache->interp, metadata.data(), count * sizeof(InterpGroup),
                                       cudaMemcpyHostToDevice));
                    fprintf(stderr, "[coherent] interpolation address cache: %zu bytes, mode=%d\n",
                            count * sizeof(InterpGroup), session.interp_mode);
                }
            }
        }
        if (session.merge_chunks && cache->interp && session.interp_mode == 8 &&
            ctx.rolling_width && session.nchunks > 1) {
            std::vector<InterpTile> tiles;
            for (int first = 0; first < (int)chunks;) {
                int last = first + 1;
                const long long origin = session.cstarts[first];
                const auto end = [&](int region) {
                    return region < (int)chunks ? session.cstarts[region] : session.total;
                };
                while (last < (int)chunks && end(last + 1) - origin <= session.Nprof)
                    ++last;
                const size_t tile_start = tiles.size();
                for (int c = first; c < last; ++c) {
                    const long long begin = session.cstarts[c];
                    const int n = (int)(end(c + 1) - begin);
                    const int offset = (int)(begin - origin);
                    const int ng = (end(c + 1) - 1) / CS_DIRECT_GROUP_V - begin / CS_DIRECT_GROUP_V + 1;
                    const int active = cache->active[c];
                    for (int tile = 0; tile < (active + 7) / 8; ++tile)
                        for (int group = 0; group < ng; ++group)
                            tiles.push_back({cache->entries + c * ctx.nh,
                                cache->interp + cache->interp_offsets[c], offset, n, group, ng,
                                tile, active, (int)(begin % CS_DIRECT_GROUP_V)});
                }
                cache->batches.push_back({first, last, (int)(end(last) - origin),
                                          tile_start, tiles.size() - tile_start});
                cache->max_regions = std::max(cache->max_regions, last - first);
                first = last;
            }
            // Don't create device buffers if the harmonic boundaries already
            // occupy one launch each.
            if (cache->max_regions > 1 && !tiles.empty()) {
                cache->tiles = upload_array(tiles.data(), tiles.size());
                cache->device_shapes = upload_array(cache->shapes.data(), cache->shapes.size());
                const size_t count_bytes = cache->max_regions * branches * sizeof(int);
                for (int s = 0; s < CS_GPU_NST; ++s) {
                    CS_CUDA(cudaMalloc((void **)&cache->device_counts[s], count_bytes));
                    CS_CUDA(cudaMallocHost((void **)&cache->host_counts[s], count_bytes));
                    CS_CUDA(cudaMallocHost((void **)&cache->host_folds[s],
                        (size_t)cache->max_regions * session.ndec * sizeof(FoldK)));
                }
                fprintf(stderr, "[coherent] merged CUDA batches: %zu for %zu harmonic regions\n",
                        cache->batches.size(), chunks);
            } else {
                cache->batches.clear();
            }
        }
        return cache.release();
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

extern "C" GpuSession *cs_gpu_session_create(
        const FFTFile *ft, const SearchParams *p,
        const DirectPlanSet *dplans, const long long *cstarts, long long total,
        int Nprof, long long nchunks, double r_lo, double lodr, int device)
{
    GpuSession *S = (GpuSession *)calloc(1, sizeof(GpuSession));
    if (!S) { cs_search_set_error("cannot allocate CUDA session"); return NULL; }
    try {
    S->p = p;
    S->device = device;
    S->Nprof = Nprof;
    S->total = total;
    S->nchunks = nchunks;
    S->N = ft->N;
    S->namps = ft->namps;
    S->T = ft->T;
    S->r_lo = r_lo;
    S->lodr = lodr;
    S->nyq = (double)ft->N / 2.0;
    S->host_plans = *dplans;
    S->cstarts = (long long *)malloc((size_t)nchunks * sizeof(long long));
    CS_HOST(S->cstarts);
    if (!S->cstarts) { free(S); return NULL; }
    memcpy(S->cstarts, cstarts, (size_t)nchunks * sizeof(long long));

    GpuCtx &ctx = S->ctx;
    ctx.device = device;
    ctx.is_f64 = (p->precision == CS_PREC_F64);
    ctx.nh = p->nharms;
    ctx.Nprof = Nprof;
    ctx.nbins = 2 * ctx.nh;
    const size_t csz = ctx.is_f64 ? sizeof(double2) : sizeof(float2);
    const size_t tsz = ctx.is_f64 ? sizeof(double) : sizeof(float);

    CS_CUDA(select_device_if_needed(device));
    /* Blocking (not cudaStreamNonBlocking) streams execute consecutive
     * chunks; ordering against the legacy default stream keeps the one-time
     * table uploads (widths, fold banks, amps) safely ahead of every chunk. */
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        CS_CUDA(cudaStreamCreate(&ctx.st[s]));
        CS_CUDA(cudaEventCreate(&ctx.ev[s]));
        ctx.base_shapeH[s] = -1;
        ctx.fshape_gen[s] = -1;
    } }

    /* Borrow resident caller spectra; allocate an upload buffer only for host input. */
    ctx.namps = ft->namps;
    if (!ft->device_amps)
        CS_CUDA(cudaMalloc(&ctx.d_amps, (size_t)ctx.namps * sizeof(float2)));

    /* harmonic plans */
    ctx.h_plans = upload_plans(dplans, &ctx.d_plans, &ctx.d_plans_arena);
    CS_HOST(ctx.h_plans);

    /* decimation factors */
    int ndec = 0;
    { int i; for (i = 0; i < p->ndecim; i++) if (p->decimations[i] > 1) ndec++; }
    ctx.ndecim = ndec;
    ctx.decims = (GpuDecim *)calloc((size_t)(ndec ? ndec : 1), sizeof(GpuDecim));
    CS_HOST(ctx.decims);
    S->ndec = ndec;

    /* workspaces: one spectrum/profile pair per stream */
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        CS_CUDA(cudaMalloc(&ctx.d_ftprofs[s], (size_t)(ctx.nh + 1) * Nprof * csz));
        CS_CUDA(cudaMalloc(&ctx.d_profs[s], (size_t)ctx.nbins * Nprof * tsz));
    } }

    int n2 = ctx.nbins;
    int inembed = ctx.nh + 1, onembed = n2;
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        CS_CUFFT(cufftPlanMany(&ctx.plan_base[s], 1, &n2, &inembed, 1, ctx.nh + 1,
                                  &onembed, 1, n2,
                                  ctx.is_f64 ? CUFFT_Z2D : CUFFT_C2R, Nprof));
        CS_CUFFT(cufftSetStream(ctx.plan_base[s], ctx.st[s]));
    } }

    {
        int wbuf[256];
        ctx.nw_base = ladder_boxcar_widths(ctx.nbins, 1, p, wbuf, 256);
        ctx.wmax_base = wbuf[ctx.nw_base - 1];
        ctx.h_widths_base = (int *)malloc((size_t)ctx.nw_base * sizeof(int));
    CS_HOST(ctx.h_widths_base);
        memcpy(ctx.h_widths_base, wbuf, (size_t)ctx.nw_base * sizeof(int));
        ctx.d_widths_base = upload_array(wbuf, (size_t)ctx.nw_base);
    }
    { int s; for (s = 0; s < CS_GPU_NST; s++)
        CS_CUDA(cudaMalloc((void **)&ctx.d_shape_base[s],
                              (size_t)ctx.nw_base * sizeof(double))); }

    { int di = 0; { int i; for (i = 0; i < p->ndecim; i++) {
        const int k = p->decimations[i];
        if (k <= 1) continue;
        GpuDecim *d = &ctx.decims[di];
        d->k = k;
        d->Hk = ctx.nh / k;
        d->nbins = 2 * d->Hk;
        d->slot = di + 1;
        int wbuf[256];
        d->nw = ladder_boxcar_widths(d->nbins, k, p, wbuf, 256);
        d->wmax = wbuf[d->nw - 1];
        { int s; for (s = 0; s < CS_GPU_NST; s++) d->shapeH[s] = -1; }
        d->h_widths = (int *)malloc((size_t)d->nw * sizeof(int));
    CS_HOST(d->h_widths);
        memcpy(d->h_widths, wbuf, (size_t)d->nw * sizeof(int));
        d->d_widths = upload_array(wbuf, (size_t)d->nw);
        d->fold = (ctx.nh % k == 0) && (d->nbins * k == 2 * ctx.nh);
        di++;
    } } }

    constexpr int base_widths[] = {1, 2, 3, 4, 6};
    constexpr int fold_widths[] = {2, 3, 4, 6};
    ctx.rolling_width = !ctx.is_f64 && ctx.nbins == H120_BINS && ndec > 0 &&
        ctx.nw_base == 5 && memcmp(ctx.h_widths_base, base_widths, sizeof(base_widths)) == 0;
    for (int d = 0; d < ndec && ctx.rolling_width; ++d)
        ctx.rolling_width = ctx.decims[d].nw == 4 &&
            memcmp(ctx.decims[d].h_widths, fold_widths, sizeof(fold_widths)) == 0;

    /* Decide whether the fold path fits: it needs the base prefix plus the
     * largest folded prefix in shared memory and f32 keeps us under the 48 KB
     * static limit.  If not, every decimation keeps its cuFFT plan. */
    { size_t maxnk = 0, maxw = 0;
      { int d; for (d = 0; d < ndec; d++) if (ctx.decims[d].fold) {
          if ((size_t)ctx.decims[d].nbins > maxnk) maxnk = ctx.decims[d].nbins;
          if ((size_t)ctx.decims[d].wmax > maxw) maxw = ctx.decims[d].wmax;
      } }
      ctx.fold_shared = ((size_t)(ctx.nbins + 1) + maxnk + maxw + 1) * 32 * tsz;
      if (ctx.is_f64 || ctx.fold_shared > 48u * 1024u) {
          { int d; for (d = 0; d < ndec; d++) ctx.decims[d].fold = 0; }
          ctx.fold_shared = 0;
      }
    }
    { int nw_all = 0, nf = 0;
      { int d; for (d = 0; d < ndec; d++) {
          if (!ctx.decims[d].fold) continue;
          nf++;
          nw_all += ctx.decims[d].nw;
      } }
      ctx.nfold = nf;
      ctx.fshape_n = nw_all;
      if (nf > 0) {
          { int s; for (s = 0; s < CS_GPU_NST; s++) {
              CS_CUDA(cudaMallocHost((void **)&ctx.h_fold[s], (size_t)ndec * sizeof(FoldK)));
              CS_CUDA(cudaMalloc((void **)&ctx.d_fold[s], (size_t)ndec * sizeof(FoldK)));
              CS_CUDA(cudaMallocHost((void **)&ctx.h_fshape[s],
                             (size_t)(nw_all ? nw_all : 1) * sizeof(double)));
              CS_CUDA(cudaMalloc((void **)&ctx.d_fshape[s],
                         (size_t)(nw_all ? nw_all : 1) * sizeof(double)));
          } }
          ctx.h_foldw = (int *)malloc((size_t)(nw_all ? nw_all : 1) * sizeof(int));
    CS_HOST(ctx.h_foldw);
          CS_CUDA(cudaMalloc((void **)&ctx.d_foldw,
                     (size_t)(nw_all ? nw_all : 1) * sizeof(int)));
          int woff = 0, soff = 0;
          { int d; for (d = 0; d < ndec; d++) {
              GpuDecim *dd = &ctx.decims[d];
              if (!dd->fold) continue;
              dd->woff = woff;
              dd->soff = soff;
              memcpy(ctx.h_foldw + woff, dd->h_widths,
                     (size_t)dd->nw * sizeof(int));
              woff += dd->nw;
              soff += dd->nw;
          } }
          if (nw_all > 0)
              CS_CUDA(cudaMemcpy(ctx.d_foldw, ctx.h_foldw,
                         (size_t)nw_all * sizeof(int), cudaMemcpyHostToDevice));
      }
    }

    { int d; for (d = 0; d < ndec; d++) {
        GpuDecim *dd = &ctx.decims[d];
        if (dd->fold) continue;   /* no plan, no dprofs: metrics are folded */
        /* Read the decimated harmonics directly from d_ftprofs: input stride k,
         * batch distance nharms+1.  This removes the gather kernel and its
         * device-to-device staging buffer entirely. */
        int nbn = dd->nbins;
        int inemb = dd->Hk + 1, onemb = dd->nbins;
        { int s; for (s = 0; s < CS_GPU_NST; s++) {
            /* Fused folds need neither inverse-FFT output nor shape buffers. */
            CS_CUDA(cudaMalloc((void **)&dd->d_shape[s],
                              (size_t)dd->nw * sizeof(double)));
            CS_CUDA(cudaMalloc(&dd->d_dprofs[s],
                              (size_t)dd->nbins * Nprof * tsz));
            CS_CUFFT(cufftPlanMany(&dd->plan[s], 1, &nbn, &inemb, dd->k, ctx.nh + 1,
                                      &onemb, 1, dd->nbins,
                                      ctx.is_f64 ? CUFFT_Z2D : CUFFT_C2R, Nprof));
            CS_CUFFT(cufftSetStream(dd->plan[s], ctx.st[s]));
        } }
    } }

    /* metric outputs: counts, records and upload staging are per stream */
    ctx.rec_size = ctx.is_f64 ? sizeof(CandRec<double>)
                              : sizeof(CandRec<float>);
    ctx.max_nw = ctx.nw_base;
    { int i; for (i = 0; i < ndec; i++)
        if (ctx.decims[i].nw > ctx.max_nw) ctx.max_nw = ctx.decims[i].nw; }
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        CS_CUDA(cudaMalloc((void **)&ctx.d_counts[s],
                              (size_t)(ndec + 1) * sizeof(int)));
        CS_CUDA(cudaMallocHost((void **)&ctx.h_counts[s],
                              (size_t)(ndec + 1) * sizeof(int)));
        /* Candidate records are tiny and sparse: the metric kernels write
         * them straight into mapped pinned host memory; one event per chunk
         * leaves counts and records ready with no extra copies. */
        CS_CUDA(cudaHostAlloc(&ctx.h_records[s],
                                 (size_t)(ndec + 1) * Nprof * ctx.rec_size,
                                 cudaHostAllocMapped));
        CS_CUDA(cudaHostGetDevicePointer(&ctx.d_records[s], ctx.h_records[s], 0));
        CS_CUDA(cudaMallocHost((void **)&ctx.h_entries[s],
                                 (size_t)ctx.nh * sizeof(ActiveEntry)));
        CS_CUDA(cudaMalloc((void **)&ctx.d_entries[s],
                                 (size_t)ctx.nh * sizeof(ActiveEntry)));
        CS_CUDA(cudaMallocHost((void **)&ctx.h_zerocols[s],
                                 (size_t)(ctx.nh + 1) * sizeof(int)));
        CS_CUDA(cudaMalloc((void **)&ctx.d_zerocols[s],
                                 (size_t)(ctx.nh + 1) * sizeof(int)));
        ctx.h_shapes[s] = (double *)malloc(
            (size_t)(ndec + 1) * ctx.max_nw * sizeof(double));
    CS_HOST(ctx.h_shapes[s]);
    } }
    ctx.h_filled = (uint8_t *)malloc((size_t)ctx.nh);
    CS_HOST(ctx.h_filled);
    ctx.h_filled_prev = (uint8_t *)malloc((size_t)ctx.nh);
    CS_HOST(ctx.h_filled_prev);
    ctx.region_valid = 0;
    ctx.sig_decim_r = (double *)calloc((size_t)(ndec ? ndec : 1), sizeof(double));
    CS_HOST(ctx.sig_decim_r);
    ctx.nfd_decim_r = (int *)calloc((size_t)(ndec ? ndec : 1), sizeof(int));
    CS_HOST(ctx.nfd_decim_r);

    /* dynamic shared memory opt-in for the largest metric kernel */
    {
        int max_nb = ctx.nbins, max_wm = ctx.wmax_base;
        { int i; for (i = 0; i < ndec; i++) {
            if (ctx.decims[i].nbins > max_nb) max_nb = ctx.decims[i].nbins;
            if (ctx.decims[i].wmax > max_wm) max_wm = ctx.decims[i].wmax;
        } }
        size_t shmem = (size_t)(max_nb + max_wm + 1) * 32 * tsz;
        cudaDeviceProp prop;
        CS_CUDA(cudaGetDeviceProperties(&prop, device));
        // Measured on the SM60, SM61 and SM75 CRAFTS workers. These modes
        // are used only with the immutable H=120 chunk cache.
        const int arch = prop.major * 10 + prop.minor;
        if (arch == 60 || arch == 61 || arch == 75) {
            S->interp_mode = 8;
            S->branch_warps = 8;
            // Pascal benefits from cooperative, coalesced profile reads.
            S->preload_score = arch == 60 || arch == 61;
        }
        const char *merge = getenv("COH_MERGE_CHUNKS");
        S->merge_chunks = merge ? atoi(merge) != 0 :
            arch == 60 || arch == 61 || arch == 75 || arch == 86;
        if (S->merge_chunks) S->interp_mode = 8;
        const char *interp = getenv("COH_INTERP_MODE");
        const char *branches = getenv("COH_BRANCH_WARPS");
        const char *preload = getenv("COH_SCORE_PRELOAD");
        if (interp) S->interp_mode = atoi(interp);
        if (branches) S->branch_warps = atoi(branches);
        if (preload) S->preload_score = atoi(preload) != 0;
        if ((long long)shmem > (long long)prop.sharedMemPerBlockOptin) {
            fprintf(stderr, "Error: metric kernel needs %zu bytes of shared memory "
                            "but device %d allows %zu\n", shmem, device,
                    (size_t)prop.sharedMemPerBlockOptin);
            gpu_fail("metric shared memory", "requested shared memory exceeds device limit", -1, __LINE__);
        }
        if (ctx.is_f64)
            CS_CUDA(cudaFuncSetAttribute((const void *)metric_kernel<double>,
                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem));
        else
            CS_CUDA(cudaFuncSetAttribute((const void *)metric_kernel<float>,
                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem));
    }

    S->crafts_cache = build_crafts_chunk_cache(*S, ft);
    if (S->crafts_cache && ctx.rolling_width && S->branch_warps)
        fprintf(stderr, "[coherent] independent fold branches: %d warps, preload %d\n",
                S->branch_warps, int(S->preload_score));
    return S;
    } catch (const GpuFailure &) {
        cs_gpu_session_free(S);
        return NULL;
    }
}
extern "C" CandidateList cs_gpu_session_run(GpuSession *S, const FFTFile *ft,
                                             double threshold)
{
    return cs_gpu_session_run_bounded(S, ft, threshold, INFINITY);
}

extern "C" CandidateList cs_gpu_session_run_bounded(GpuSession *S, const FFTFile *ft,
                                             double threshold, double output_r)
{
    return cs_gpu_session_run_thresholds(S, ft, threshold, output_r, NULL);
}

extern "C" CandidateList cs_gpu_session_run_thresholds(GpuSession *S, const FFTFile *ft,
                                             double threshold, double output_r,
                                             const double *period_thresholds)
{
    CandidateList cands;
    candlist_init(&cands);
    if (!S) { cs_search_set_error("NULL CUDA session"); return cands; }
    try {
    GpuCtx &ctx = S->ctx;
    CS_CUDA(select_device_if_needed(S->device));
    const int ndec = S->ndec;
    const int Nprof = S->Nprof;
    const long long total = S->total;
    const long long nchunks = S->nchunks;
    const long long *cstarts = S->cstarts;
    const double r_lo = S->r_lo;
    const double lodr = S->lodr;
    const double nyq = S->nyq;
    // Each decimation reports the spin frequency k * f_base. Its valid
    // trials form a prefix, so exclude out-of-band work before fold/FFT.
    const CraftsChunkCache *cache = S->crafts_cache;
    const int interp_mode = S->interp_mode;
    const int branch_mode = cache ? S->branch_warps : 0;
    const bool preload_score = cache && S->preload_score;
    // chunk_starts() takes the union of harmonic-change trials and regular
    // block boundaries. For a multiple of 4096, every current chunk begins
    // on a reference boundary. Only interior multiples of 4096 can be missing.
    const auto trial_r = [=](long long chunk_start, int local) {
        const long long trial = chunk_start + local;
        if (cache && Nprof % 4096 == 0) {
            const long long ref = trial / 4096 * 4096;
            if (ref > chunk_start) chunk_start = ref;
        }
        return (r_lo + (double)chunk_start * lodr) + (double)(trial - chunk_start) * lodr;
    };
    const auto branch_trials = [=](int k, long long chunk_start, int n) {
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            const double r = (double)k * trial_r(chunk_start, mid);
            if (r < nyq && r <= output_r) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    const auto metric_cut = [=](int k, long long chunk_start, int n) {
        MetricCut cut = {{threshold, threshold, threshold, threshold}, {n, n, n}};
        if (!period_thresholds) return cut;

        // Use the reported spin k*f, including the reference chunk rounding.
        // Exactly 1, 10 or 100 Hz belongs to the longer-period band.
        const double edges[] = {1.0, 10.0, 100.0};
        const auto spin = [&](int local) {
            return (double)k * trial_r(chunk_start, local) / ft->T;
        };
        const double f0 = spin(0), f1 = spin(n - 1);
        int band = (f0 > 1.0) + (f0 > 10.0) + (f0 > 100.0);
        cut.floor[0] = fmax(threshold, period_thresholds[3 - band]);
        int split = 0;
        for (; band < 3 && f1 > edges[band]; ++band) {
            const double next = fmax(threshold, period_thresholds[2 - band]);
            if (next == cut.floor[split]) continue;
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (spin(mid) <= edges[band]) lo = mid + 1;
                else hi = mid;
            }
            cut.first[split++] = lo;
            cut.floor[split] = next;
        }
        return cut;
    };
    const SearchParams *p = S->p;
    const cufftType fft_type = ctx.is_f64 ? CUFFT_Z2D : CUFFT_C2R;
    const bool share_base_prefix = ctx.nfold > 0 &&
        ctx.fold_shared >= (size_t)(ctx.nbins + 1 + ctx.wmax_base) * 32 * sizeof(float);

    if (ft->namps != ctx.namps || ft->N != S->N) {
        fprintf(stderr, "Error: GPU session built for N=%lld/%lld amps but the "
                        "input has N=%lld/%lld\n",
                S->N, ctx.namps, ft->N, ft->namps);
        gpu_fail("input geometry", "GPU session/input mismatch", -1, __LINE__);
    }
    const float2 *input_amps = (const float2 *)ft->device_amps;
    if (!input_amps && ctx.namps > 0) {
        if (!ctx.d_amps)
            CS_CUDA(cudaMalloc(&ctx.d_amps, (size_t)ctx.namps * sizeof(float2)));
        CS_CUDA(cudaMemcpy(ctx.d_amps, ft->amps, (size_t)ctx.namps * sizeof(float2),
                   cudaMemcpyHostToDevice));
        input_amps = (const float2 *)ctx.d_amps;
    }

    const bool merged = cache && !cache->batches.empty();
    const long long launches = merged ? (long long)cache->batches.size() : nchunks;
    const int count_stride = ndec + 1;
    const auto region_end = [&](long long c) { return c < nchunks ? cstarts[c] : total; };
    const auto harvest = [&](long long batch_index) {
        const int s = batch_index % CS_GPU_NST;
        const long long first = merged ? cache->batches[batch_index].first : batch_index;
        const long long last = merged ? cache->batches[batch_index].last : first + 1;
        const int *counts = merged ? cache->host_counts[s] : ctx.h_counts[s];
        CS_CUDA(cudaEventSynchronize(ctx.ev[s]));
        for (long long c = first; c < last; ++c) {
            const int offset = (int)(cstarts[c] - cstarts[first]);
            const int n = (int)(region_end(c + 1) - cstarts[c]);
            for (int sl = 0; sl <= ndec && sl < 64; ++sl) {
                const int cnt = std::min(counts[(c - first) * count_stride + sl], n);
                if (cnt <= 0) continue;
                char *base = (char *)ctx.h_records[s] +
                             ((size_t)sl * Nprof + offset) * ctx.rec_size;
                CandRec<float> *rf = (CandRec<float> *)base;
                CandRec<double> *rd = (CandRec<double> *)base;
                if (ctx.is_f64) qsort(rd, (size_t)cnt, ctx.rec_size, rec_cmp_d);
                else qsort(rf, (size_t)cnt, ctx.rec_size, rec_cmp_f);
                const int kh = sl != 0 ? ctx.decims[sl - 1].Hk : ctx.nh;
                const double kmul = sl != 0 ? (double)ctx.decims[sl - 1].k : 1.0;
                for (int q = 0; q < cnt; ++q) {
                    const int j = ctx.is_f64 ? rd[q].j : rf[q].j;
                    const double metric = ctx.is_f64 ? rd[q].m : (double)rf[q].m;
                    if (!(metric > threshold)) continue;
                    const double rfreq = trial_r(cstarts[c], j);
                    const double rsel = kmul != 1.0 ? kmul * rfreq : rfreq;
                    if (sl != 0 && !(rsel < nyq)) continue;
                    Candidate cd;
                    cd.freq = rsel / ft->T;
                    cd.metric = metric;
                    cd.r = rsel;
                    cd.nharm = kh;
                    cd.ducy = (ctx.is_f64 ? rd[q].width : rf[q].width) / (2.0 * kh);
                    candlist_push(&cands, cd);
                }
            }
        }
    };

    const auto score_region = [&](long long c, long long first, int s, int *counts) {
        const cudaStream_t stm = ctx.st[s];
        const long long i0 = cstarts[c];
        const int n = (int)(region_end(c + 1) - i0);
        const int row_offset = (int)(i0 - cstarts[first]);
        // A branch can emit at most one candidate per trial. Allocate its
        // original region within the common Nprof-sized record bank.
        int *region_counts = counts + (c - first) * count_stride;
        auto *records = (CandRec<float> *)ctx.d_records[s] + row_offset;
        auto *profiles = (const float *)ctx.d_profs[s] + (size_t)row_offset * ctx.nbins;

        /* Which harmonics carry data for this whole chunk. */
        int nactive = 0;
        const long long t_first = (i0 / CS_DIRECT_GROUP_V) * CS_DIRECT_GROUP_V;
        const long long t_last =
            ((i0 + n - 1) / CS_DIRECT_GROUP_V) * CS_DIRECT_GROUP_V +
            (CS_DIRECT_GROUP_V - 1);
        const long long g0 = t_first / CS_DIRECT_GROUP_V;
        const int ngroups = (int)(t_last / CS_DIRECT_GROUP_V - g0 + 1);

        const ActiveEntry *entries = ctx.d_entries[s];
        const int *zero_cols = ctx.d_zerocols[s];
        const double *chunk_shapes = nullptr;
        if (cache) {
            nactive = cache->active[c];
            memcpy(ctx.h_filled, cache->filled.data() + c * ctx.nh, (size_t)ctx.nh);
            entries = cache->entries + c * ctx.nh;
            zero_cols = cache->zero_cols + c * (ctx.nh + 1);
            chunk_shapes = cache->shapes.data() + c * (ndec + 1) * ctx.max_nw;
        } else {
            nactive = chunk_harmonics(S->host_plans, ft, p, i0, i0 + n - 1,
                                      ctx.h_filled, ctx.h_entries[s], ctx.h_zerocols[s]);
        }

        // Within a region, analytic sigmas only depend on the filled harmonics.
        int region_changed =
            !ctx.region_valid ||
            memcmp(ctx.h_filled, ctx.h_filled_prev, (size_t)ctx.nh) != 0;
        if (region_changed) {
            memcpy(ctx.h_filled_prev, ctx.h_filled, (size_t)ctx.nh);
            ctx.region_valid = 1;
            ctx.sig_base_r = analytic_sigma(ctx.h_filled, 1, ctx.nh);
            ctx.nfd_base_r = 0;
            { int h; for (h = 1; h <= ctx.nh; h++)
                ctx.nfd_base_r += ctx.h_filled[h - 1] ? 1 : 0; }
            { int d; for (d = 0; d < ndec; d++) {
                GpuDecim *dd = &ctx.decims[d];
                ctx.sig_decim_r[d] = analytic_sigma(ctx.h_filled, dd->k, dd->Hk);
                ctx.nfd_decim_r[d] = 0;
                { int h; for (h = 1; h <= dd->Hk; h++)
                    ctx.nfd_decim_r[d] += ctx.h_filled[h * dd->k - 1] ? 1 : 0; }
            } }
        }

        if (!merged) {
            /* Columns the interp pass will not touch: DC plus inactive harmonics. */
            /* NOTE: cuFFT's C2R destroys its input array (out-of-place included),
             * so the inactive/DC columns are clobbered by every exec and must be
             * re-zeroed each chunk; skipping this when the region is unchanged
             * leaks the clobbered values into the next chunk's transform. */
            const int nc = ctx.nh + 1 - nactive;
            if (!cache) {
                CS_CUDA(cudaMemcpyAsync(ctx.d_zerocols[s], ctx.h_zerocols[s], nc * sizeof(int),
                                        cudaMemcpyHostToDevice, stm));
            }
            const int zb = 256;
            const int rows_per_block = nc < 8 ? zb : zb / 16;
            const int zg = (n + rows_per_block - 1) / rows_per_block;
            if (ctx.is_f64)
                zero_cols_kernel<double2><<<zg, zb, 0, stm>>>(
                    (double2 *)ctx.d_ftprofs[s], ctx.nh + 1, n, zero_cols, nc);
            else
                zero_cols_kernel<float2><<<zg, zb, 0, stm>>>(
                    (float2 *)ctx.d_ftprofs[s], ctx.nh + 1, n, zero_cols, nc);

            if (nactive > 0) {
                if (!cache) {
                    CS_CUDA(cudaMemcpyAsync(ctx.d_entries[s], ctx.h_entries[s],
                                            (size_t)nactive * sizeof(ActiveEntry),
                                            cudaMemcpyHostToDevice, stm));
                }
                const int warps = 4;
                dim3 grid((ngroups + warps - 1) / warps, nactive);
                if (ctx.is_f64)
                    interp_kernel<double2><<<grid, 32 * warps, 0, stm>>>(
                        (double2 *)ctx.d_ftprofs[s], input_amps,
                        ctx.namps, ctx.nh, i0, n, ctx.d_plans, entries,
                        g0, ngroups);
                else if (cache && cache->interp) {
                    const InterpGroup *data = cache->interp + cache->interp_offsets[c];
                    if (interp_mode == 4)
                        interp_tiled_kernel<4><<<dim3(ngroups, (nactive + 3) / 4), 128, 0, stm>>>(
                            (float2 *)ctx.d_ftprofs[s], input_amps, ctx.namps, ctx.nh, i0, n,
                            ctx.d_plans, entries, g0, ngroups, nactive, data);
                    else if (interp_mode == 8)
                        interp_tiled_kernel<8><<<dim3(ngroups, (nactive + 7) / 8), 256, 0, stm>>>(
                            (float2 *)ctx.d_ftprofs[s], input_amps, ctx.namps, ctx.nh, i0, n,
                            ctx.d_plans, entries, g0, ngroups, nactive, data);
                    else
                        interp_kernel<float2, true><<<grid, 32 * warps, 0, stm>>>(
                            (float2 *)ctx.d_ftprofs[s], input_amps, ctx.namps, ctx.nh, i0, n,
                            ctx.d_plans, entries, g0, ngroups, data);
                } else
                    interp_kernel<float2><<<grid, 32 * warps, 0, stm>>>(
                        (float2 *)ctx.d_ftprofs[s], input_amps,
                        ctx.namps, ctx.nh, i0, n, ctx.d_plans, entries,
                        g0, ngroups);
            }

            /* base fold */
            const cufftHandle base_plan = plan_batch(ctx.plan_base[s], ctx.tail_base[s],
                n, Nprof, ctx.nbins, 1, ctx.nh + 1, fft_type, stm);
            if (ctx.is_f64)
                CS_CUFFT(cufftExecZ2D(base_plan,
                             (cufftDoubleComplex *)ctx.d_ftprofs[s],
                             (double *)ctx.d_profs[s]));
            else
                CS_CUFFT(cufftExecC2R(base_plan,
                             (cufftComplex *)ctx.d_ftprofs[s],
                             (float *)ctx.d_profs[s]));
        }

        const size_t shape_offset = (size_t)c * (ndec + 1) * ctx.max_nw;
        const double *base_shape = merged ? cache->device_shapes + shape_offset : ctx.d_shape_base[s];
        const auto load_shape = [&](double *out, int slot, int bins, const int *widths,
                                    int nw, int k, int hk) {
            if (chunk_shapes) memcpy(out, chunk_shapes + slot * ctx.max_nw, nw * sizeof(double));
            else boxcar_shape(out, bins, widths, nw, ctx.h_filled, k, hk);
        };
        double sig = ctx.sig_base_r;
        int nf = ctx.nfd_base_r;
        if (!merged && ctx.base_shapeH[s] != nf) {
            load_shape(ctx.h_shapes[s], 0, ctx.nbins, ctx.h_widths_base, ctx.nw_base, 1, ctx.nh);
            CS_CUDA(cudaMemcpyAsync(ctx.d_shape_base[s], ctx.h_shapes[s],
                            (size_t)ctx.nw_base * sizeof(double),
                            cudaMemcpyHostToDevice, stm));
            ctx.base_shapeH[s] = nf;
        }
        const double sig_base = sig;
        const float sig_base_f32 = (float)sig_base;
        const float base_inv_f32 = sig_base_f32 > 0.0f ? 1.0f / sig_base_f32 : 0.0f;
        const MetricCut base_cut = metric_cut(1, i0, n);

        /* Decimations with k | nharms: one kernel folds each of them straight
         * out of the prefix sums used to score the base profile. */
        bool base_scored = false;
        if (ctx.nfold > 0) {
            int nfd_tot = 0, shape_dirty = 0;
            FoldK *fold_staging = merged ? cache->host_folds[s] + (c - first) * ndec : ctx.h_fold[s];
            { int d; for (d = 0; d < ndec; d++) {
                GpuDecim *dd = &ctx.decims[d];
                if (!dd->fold) continue;
                const int nvalid = branch_trials(dd->k, i0, n);
                if (nvalid <= 0) continue;
                sig = ctx.sig_decim_r[d];
                int nfd = ctx.nfd_decim_r[d];
                if (!merged && dd->shapeH[s] != nfd) {
                    load_shape(ctx.h_fshape[s] + dd->soff, d + 1, dd->nbins, dd->h_widths,
                               dd->nw, dd->k, dd->Hk);
                    dd->shapeH[s] = nfd;
                    shape_dirty = 1;
                }
                FoldK F;
                F.k = dd->k; F.nk = dd->nbins; F.nw = dd->nw; F.wmax = dd->wmax;
                F.woff = dd->woff;
                F.soff = merged ? shape_offset + (d + 1) * ctx.max_nw : dd->soff;
                F.nvalid = nvalid; F.slot = dd->slot;
                F.invsigma = sig > 0.0 ? 1.0 / sig : 0.0;
                F.cut = metric_cut(dd->k, i0, nvalid);
                fold_staging[nfd_tot++] = F;
            } }
            if (nfd_tot > 0 || (isfinite(output_r) && share_base_prefix)) {
                if (nfd_tot > 0)
                    CS_CUDA(cudaMemcpyAsync(ctx.d_fold[s], fold_staging,
                                (size_t)nfd_tot * sizeof(FoldK),
                                cudaMemcpyHostToDevice, stm));
                if (shape_dirty)
                    CS_CUDA(cudaMemcpyAsync(ctx.d_fshape[s], ctx.h_fshape[s],
                                    (size_t)ctx.fshape_n * sizeof(double),
                                    cudaMemcpyHostToDevice, stm));
                const double *fold_shapes = merged ? cache->device_shapes : ctx.d_fshape[s];
                const int grid_f = (n + 31) / 32;
                const bool rolling = share_base_prefix && ctx.rolling_width;
                auto kernel = rolling ? fold_metric_kernel<float, true, true> :
                    ctx.nbins == H120_BINS ? fold_metric_kernel<float, true> :
                    fold_metric_kernel<float, false>;
                const size_t shared = rolling ? (size_t)(ctx.nbins + 1) * 32 * sizeof(float)
                                              : ctx.fold_shared;
                if (rolling && (branch_mode == 2 || branch_mode == 4 || branch_mode == 8)) {
                    auto branched = branch_mode == 2 ? fold_metric_branch_kernel<2> :
                                    branch_mode == 4 ? fold_metric_branch_kernel<4> :
                                                       fold_metric_branch_kernel<8>;
                    if (preload_score) branched = branch_mode == 2 ? fold_metric_branch_kernel<2, true> :
                        branch_mode == 4 ? fold_metric_branch_kernel<4, true> : fold_metric_branch_kernel<8, true>;
                    branched<<<grid_f, branch_mode * 32, preload_score ? (size_t)(ctx.nbins+1)*33*sizeof(float) : shared, stm>>>(
                        profiles, n, ctx.d_fold[s], nfd_tot,
                        ctx.d_foldw, fold_shapes, base_inv_f32, base_shape,
                        region_counts, records, ctx.Nprof, base_cut);
                } else kernel<<<grid_f, 32, shared, stm>>>(
                    profiles, ctx.nbins, n,
                    ctx.d_fold[s], nfd_tot, ctx.d_foldw, fold_shapes,
                    ctx.d_widths_base, share_base_prefix ? ctx.nw_base : 0, ctx.wmax_base,
                    base_inv_f32, base_shape,
                    region_counts, records,
                    ctx.Nprof, base_cut);
                base_scored = share_base_prefix;
            }
        }
        if (!base_scored && ctx.is_f64) {
            const double invsigma = sig_base > 0.0 ? 1.0 / sig_base : 0.0;
            launch_metric<double>(&ctx, s, 0, ctx.nbins, n, ctx.d_widths_base,
                                  ctx.nw_base, ctx.wmax_base, invsigma,
                                  base_shape, base_cut, row_offset, region_counts);
        } else if (!base_scored) {
            launch_metric<float>(&ctx, s, 0, ctx.nbins, n, ctx.d_widths_base,
                                 ctx.nw_base, ctx.wmax_base, base_inv_f32,
                                 base_shape, base_cut, row_offset, region_counts);
        }

        /* decimated folds */
        { int d; for (d = 0; d < ndec; d++) {
            GpuDecim *dd = &ctx.decims[d];
            if (dd->fold) continue;
            const int nvalid = branch_trials(dd->k, i0, n);
            if (nvalid <= 0) continue;

            double *shape = ctx.h_shapes[s] + (size_t)(d + 1) * ctx.max_nw;
            sig = ctx.sig_decim_r[d];
            int nfd = ctx.nfd_decim_r[d];
            if (!merged && dd->shapeH[s] != nfd) {
                load_shape(shape, d + 1, dd->nbins, dd->h_widths, dd->nw, dd->k, dd->Hk);
                CS_CUDA(cudaMemcpyAsync(dd->d_shape[s], shape,
                                (size_t)dd->nw * sizeof(double),
                                cudaMemcpyHostToDevice, stm));
                dd->shapeH[s] = nfd;
            }

            if (!merged) {
                const cufftHandle decim_plan = plan_batch(dd->plan[s], dd->tail_plan[s],
                    nvalid, Nprof, dd->nbins, dd->k, ctx.nh + 1, fft_type, stm);
                if (ctx.is_f64)
                    CS_CUFFT(cufftExecZ2D(decim_plan,
                                 (cufftDoubleComplex *)ctx.d_ftprofs[s],
                                 (double *)dd->d_dprofs[s]));
                else
                    CS_CUFFT(cufftExecC2R(decim_plan,
                                 (cufftComplex *)ctx.d_ftprofs[s],
                                 (float *)dd->d_dprofs[s]));
            }

            const double *decim_shape = merged ? cache->device_shapes + shape_offset + (d + 1) * ctx.max_nw
                                              : dd->d_shape[s];
            const MetricCut cut = metric_cut(dd->k, i0, nvalid);
            if (ctx.is_f64) {
                double sigp = sig, invsigma = sigp > 0.0 ? 1.0 / sigp : 0.0;
                launch_metric<double>(&ctx, s, d + 1, dd->nbins, nvalid,
                                      dd->d_widths, dd->nw, dd->wmax,
                                      invsigma, decim_shape, cut, row_offset, region_counts);
            } else {
                float sigp = (float)sig, invsigma = sigp > 0.0f ? 1.0f / sigp : 0.0f;
                launch_metric<float>(&ctx, s, d + 1, dd->nbins, nvalid,
                                     dd->d_widths, dd->nw, dd->wmax,
                                     invsigma, decim_shape, cut, row_offset, region_counts);
            }
        } }

    };

    for (long long batch = 0; batch < launches; ++batch) {
        if (batch >= CS_GPU_NST) harvest(batch - CS_GPU_NST);
        const int s = batch % CS_GPU_NST;
        const cudaStream_t stm = ctx.st[s];
        const BatchRange *range = merged ? &cache->batches[batch] : nullptr;
        const long long first = range ? range->first : batch;
        const long long last = range ? range->last : first + 1;
        const size_t count_bytes = (size_t)(last - first) * count_stride * sizeof(int);
        int *counts = merged ? cache->device_counts[s] : ctx.d_counts[s];
        CS_CUDA(cudaMemsetAsync(counts, 0, count_bytes, stm));

        if (range) {
            // All logical regions keep their own interpolation jobs. The
            // transforms can share a batch because each row is independent.
            auto *spectra = (cufftComplex *)ctx.d_ftprofs[s];
            CS_CUDA(cudaMemsetAsync(spectra, 0, (size_t)range->rows * (ctx.nh + 1) * sizeof(*spectra), stm));
            if (range->tile_count != 0)
                interp_tiled_kernel<8, true><<<range->tile_count, 256, 0, stm>>>(
                    spectra, input_amps, ctx.namps, ctx.nh, 0, 0, ctx.d_plans, nullptr,
                    0, 0, 0, nullptr, cache->tiles + range->tile_start);
            const cufftHandle base = plan_batch(ctx.plan_base[s], ctx.tail_base[s],
                range->rows, Nprof, ctx.nbins, 1, ctx.nh + 1, fft_type, stm);
            CS_CUFFT(cufftExecC2R(base, spectra, (float *)ctx.d_profs[s]));
            for (int d = 0; d < ndec; ++d) {
                GpuDecim &dd = ctx.decims[d];
                if (dd.fold) continue;
                int rows = 0;
                for (long long c = first; c < last; ++c) {
                    const int n = (int)(region_end(c + 1) - cstarts[c]);
                    const int valid = branch_trials(dd.k, cstarts[c], n);
                    if (valid > 0) rows = (int)(cstarts[c] - cstarts[first]) + valid;
                }
                if (rows <= 0) continue;
                const cufftHandle plan = plan_batch(dd.plan[s], dd.tail_plan[s],
                    rows, Nprof, dd.nbins, dd.k, ctx.nh + 1, fft_type, stm);
                CS_CUFFT(cufftExecC2R(plan, spectra, (float *)dd.d_dprofs[s]));
            }
        }

        for (long long c = first; c < last; ++c)
            score_region(c, first, s, counts);

        int *host_counts = merged ? cache->host_counts[s] : ctx.h_counts[s];
        CS_CUDA(cudaMemcpyAsync(host_counts, counts, count_bytes, cudaMemcpyDeviceToHost, stm));
        CS_CUDA(cudaGetLastError());
        CS_CUDA(cudaEventRecord(ctx.ev[s], stm));
    }

    for (long long batch = std::max(0LL, launches - CS_GPU_NST); batch < launches; ++batch)
        harvest(batch);
    return cands;
    } catch (const GpuFailure &) {
        for (int slot = 0; slot < CS_GPU_NST; ++slot)
            if (S->ctx.st[slot]) cudaStreamSynchronize(S->ctx.st[slot]);
        candlist_free(&cands);
        candlist_init(&cands);
        return cands;
    }
}

extern "C" void cs_gpu_session_free(GpuSession *S)
{
    if (!S) return;
    GpuCtx &ctx = S->ctx;
    int previous_device = S->device;
    cudaGetDevice(&previous_device);
    cudaSetDevice(S->device);
    for (int slot = 0; slot < CS_GPU_NST; ++slot)
        if (ctx.st[slot]) cudaStreamSynchronize(ctx.st[slot]);
    const int ndec = ctx.decims ? S->ndec : 0;
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        cudaFree(ctx.d_counts[s]);
        if (ctx.h_counts[s]) cudaFreeHost(ctx.h_counts[s]);
        if (ctx.h_records[s]) cudaFreeHost(ctx.h_records[s]);   /* also releases the mapped view */
        cudaFree(ctx.d_entries[s]);
        if (ctx.h_entries[s]) cudaFreeHost(ctx.h_entries[s]);
        cudaFree(ctx.d_zerocols[s]);
        if (ctx.h_zerocols[s]) cudaFreeHost(ctx.h_zerocols[s]);
        free(ctx.h_shapes[s]);
        cudaFree(ctx.d_shape_base[s]);
        cudaFree(ctx.d_ftprofs[s]);
        cudaFree(ctx.d_profs[s]);
    } }
    free(ctx.h_filled);
    free(ctx.h_filled_prev);
    free(ctx.sig_decim_r);
    free(ctx.nfd_decim_r);
    { int i; for (i = 0; i < ndec; i++) {
        if (!ctx.decims[i].fold) {
            { int s; for (s = 0; s < CS_GPU_NST; s++)
                if (ctx.decims[i].plan[s]) cufftDestroy(ctx.decims[i].plan[s]);
                destroy_tails(ctx.decims[i].tail_plan[s]);
            }
            { int s; for (s = 0; s < CS_GPU_NST; s++)
                cudaFree(ctx.decims[i].d_dprofs[s]); }
        }
        cudaFree(ctx.decims[i].d_widths);
        free(ctx.decims[i].h_widths);
        { int s; for (s = 0; s < CS_GPU_NST; s++)
            cudaFree(ctx.decims[i].d_shape[s]); }
    } }
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        if (ctx.h_fold[s]) cudaFreeHost(ctx.h_fold[s]);
        cudaFree(ctx.d_fold[s]);
        if (ctx.h_fshape[s]) cudaFreeHost(ctx.h_fshape[s]);
        cudaFree(ctx.d_fshape[s]);
    } }
    free(ctx.decims);
    { int s; for (s = 0; s < CS_GPU_NST; s++)
        if (ctx.plan_base[s]) cufftDestroy(ctx.plan_base[s]);
        destroy_tails(ctx.tail_base[s]);
    }
    cudaFree(ctx.d_widths_base);
    free(ctx.h_widths_base);
    free(ctx.h_plans);
    cudaFree(ctx.d_plans_arena);
    cudaFree(ctx.d_plans);
    cudaFree(ctx.d_amps);
    if (ctx.h_foldw) free(ctx.h_foldw);
    cudaFree(ctx.d_foldw);
    { int s; for (s = 0; s < CS_GPU_NST; s++) {
        if (ctx.ev[s]) cudaEventDestroy(ctx.ev[s]);
        if (ctx.st[s]) cudaStreamDestroy(ctx.st[s]);
    } }
    delete S->crafts_cache;
    free(S->cstarts);
    free(S);
    cudaSetDevice(previous_device);
}

/* Single-file entry point kept for the existing call sites. */
extern "C" CandidateList cs_gpu_search_region(
        const FFTFile *ft, const SearchParams *p,
        const DirectPlanSet *dplans, const long long *cstarts, long long total,
        int Nprof, long long nchunks, double r_lo, double r_hi, double lodr,
        double threshold, int device)
{
    (void)r_hi;
    GpuSession *S = cs_gpu_session_create(ft, p, dplans, cstarts, total, Nprof,
                                          nchunks, r_lo, lodr, device);
    if (!S) {
        CandidateList empty;
        candlist_init(&empty);
        return empty;
    }
    CandidateList c = cs_gpu_session_run(S, ft, threshold);
    cs_gpu_session_free(S);
    return c;
}

extern "C" int cs_gpu_session_matches(const GpuSession *S, const FFTFile *ft,
                                      const SearchParams *p, int Nprof,
                                      long long total, double r_lo,
                                      double lodr, int device)
{
    if (!S) return 0;
    return S->p == p && S->device == device && S->Nprof == Nprof &&
           S->total == total && S->T == ft->T && S->N == ft->N &&
           S->namps == ft->namps && S->r_lo == r_lo && S->lodr == lodr;
}

__global__ void cs_warp_quadratic_kernel(
    const float * __restrict__ input,
    float * __restrict__ output,
    int64_t nsamples,
    double accel_fact)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= nsamples) return;

    double x = static_cast<double>(idx);
    int64_t src = llround(x + accel_fact * x * (x - static_cast<double>(nsamples)));
    output[idx] = (src >= 0LL && src < nsamples) ? input[src] : 0.0f;
}

extern "C" int cs_cuda_warp(const float *d_in, float *d_out, long long nsamples,
                            double accel, double dt, void *stream)
{
    try {
    if (std::abs(accel) < 1e-12) {
        if (d_in != d_out) {
            CS_CUDA(cudaMemcpyAsync(d_out, d_in, nsamples * sizeof(float),
                            cudaMemcpyDeviceToDevice, (cudaStream_t)stream));
        }
        CS_CUDA(cudaStreamSynchronize((cudaStream_t)stream));
        return 0;
    }
    const double accel_fact = (accel * dt) / (2.0 * 299792458.0);
    constexpr int kThreads = 256;
    int blocks = (int)((nsamples + kThreads - 1) / kThreads);
    cs_warp_quadratic_kernel<<<blocks, kThreads, 0, (cudaStream_t)stream>>>(
        d_in, d_out, (int64_t)nsamples, accel_fact);
    CS_CUDA(cudaGetLastError());
    CS_CUDA(cudaStreamSynchronize((cudaStream_t)stream));
    return 0;
    } catch (const GpuFailure &) {
        cudaStreamSynchronize((cudaStream_t)stream);
        return -1;
    }
}
