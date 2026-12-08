/*
 * Zaplist support (PRESTO accelsearch -zaplist semantics).
 *
 * Each line of a zaplist holds a frequency (Hz) and width (Hz).  Lines
 * beginning with '#' are comments; lines beginning with 'B' are barycentric
 * frequencies and are used as-is.  Other lines are corrected by (1 + baryv).
 *
 * The bins are zapped exactly as PRESTO's zapbirds() does for an in-memory FFT:
 *   - lobin/hibin = (freq -/+ width/2) * T * scale, at least one bin wide;
 *   - sorted by lobin ascending;
 *   - bounds clamped to [1, N/2];
 *   - the mean amplitude is sqrt(0.5*(median_lo+median_hi)/-log(0.5)), where
 *     each median is over 200 bins of POWER = re^2+im^2 before/after the bird;
 *   - bins floor(lobin) .. ceil(hibin)-1 are set to (meanamp, 0).
 * Nothing is written to the input file: .fft amplitudes are mapped MAP_PRIVATE.
 */
#include "coherent_search.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef TWOPI
#define TWOPI 6.2831853071795864769252867665590057683943387987502
#endif

#define ZAP_MEDIANBINS 200
#define ZAP_GUARDBINS 100
#define ZAPSEED 1

/* Standard Mersenne Twister 19937 (2002 version), matching GNU GSL gsl_rng_mt19937 bit-for-bit */
#define MT_N 624
#define MT_M 397
#define MT_MATRIX_A 0x9908b0dfUL
#define MT_UPPER_MASK 0x80000000UL
#define MT_LOWER_MASK 0x7fffffffUL

typedef struct {
    uint32_t mt[MT_N];
    int mti;
} zap_mt19937_t;

static zap_mt19937_t g_zap_rng;
static int g_zap_rng_initialized = 0;

void zap_reset_rng(uint32_t seed)
{
    g_zap_rng.mt[0] = seed & 0xffffffffUL;
    for (g_zap_rng.mti = 1; g_zap_rng.mti < MT_N; g_zap_rng.mti++) {
        g_zap_rng.mt[g_zap_rng.mti] =
            (1812433253UL * (g_zap_rng.mt[g_zap_rng.mti - 1] ^ (g_zap_rng.mt[g_zap_rng.mti - 1] >> 30)) + g_zap_rng.mti);
        g_zap_rng.mt[g_zap_rng.mti] &= 0xffffffffUL;
    }
    g_zap_rng_initialized = 1;
}

static inline uint32_t zap_mt19937_get(zap_mt19937_t *state)
{
    uint32_t y;
    static const uint32_t mag01[2] = {0x0UL, MT_MATRIX_A};

    if (state->mti >= MT_N) {
        int kk;
        for (kk = 0; kk < MT_N - MT_M; kk++) {
            y = (state->mt[kk] & MT_UPPER_MASK) | (state->mt[kk + 1] & MT_LOWER_MASK);
            state->mt[kk] = state->mt[kk + MT_M] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        for (; kk < MT_N - 1; kk++) {
            y = (state->mt[kk] & MT_UPPER_MASK) | (state->mt[kk + 1] & MT_LOWER_MASK);
            state->mt[kk] = state->mt[kk + (MT_M - MT_N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        y = (state->mt[MT_N - 1] & MT_UPPER_MASK) | (state->mt[0] & MT_LOWER_MASK);
        state->mt[MT_N - 1] = state->mt[MT_M - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
        state->mti = 0;
    }

    y = state->mt[state->mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
}

static inline double zap_mt19937_uniform(zap_mt19937_t *state)
{
    return zap_mt19937_get(state) / 4294967296.0;
}

static inline double zap_mt19937_uniform_pos(zap_mt19937_t *state)
{
    double x;
    do {
        x = zap_mt19937_get(state) / 4294967296.0;
    } while (x == 0.0);
    return x;
}

/* Matches GSL gsl_ran_exponential: -mu * log1p(-u_pos) */
static inline double zap_mt19937_exponential(zap_mt19937_t *state, double mu)
{
    double u = zap_mt19937_uniform_pos(state);
    return -mu * log1p(-u);
}

typedef struct { double lobin, hibin; } ZapBin;

static int zapbin_cmp(const void *a, const void *b)
{
    const ZapBin *x = (const ZapBin *)a;
    const ZapBin *y = (const ZapBin *)b;
    return (x->lobin > y->lobin) - (x->lobin < y->lobin);
}

/* PRESTO median.c: Numerical-Recipes quickselect, lower median for even n.
 * Destroys the array. */
static float presto_median_lower(float arr[], int n)
{
    int low = 0, high = n - 1;
    int median = (low + high) / 2;
    for (;;) {
        if (high <= low) return arr[median];
        if (high == low + 1) {
            if (arr[low] > arr[high]) {
                float t = arr[low]; arr[low] = arr[high]; arr[high] = t;
            }
            return arr[median];
        }
        int middle = (low + high) / 2;
        if (arr[middle] > arr[high]) {
            float t = arr[middle]; arr[middle] = arr[high]; arr[high] = t;
        }
        if (arr[low] > arr[high]) {
            float t = arr[low]; arr[low] = arr[high]; arr[high] = t;
        }
        if (arr[middle] > arr[low]) {
            float t = arr[middle]; arr[middle] = arr[low]; arr[low] = t;
        }
        {
            float t = arr[middle]; arr[middle] = arr[low + 1]; arr[low + 1] = t;
        }
        int ll = low + 1, hh = high;
        for (;;) {
            do ll++; while (arr[low] > arr[ll]);
            do hh--; while (arr[hh] > arr[low]);
            if (hh < ll) break;
            float t = arr[ll]; arr[ll] = arr[hh]; arr[hh] = t;
        }
        {
            float t = arr[low]; arr[low] = arr[hh]; arr[hh] = t;
        }
        if (hh <= median) low = ll;
        if (hh >= median) high = hh - 1;
    }
}

/* Median power over `count` bins starting at `start`, clamped to the array. */
static float median_power(const float *amps, long long namps,
                          long long start, int count)
{
    if (start < 0) { count += (int)start; start = 0; }
    if (start + count > namps) count = (int)(namps - start);
    if (count <= 0) return 0.0f;
    float buf[ZAP_MEDIANBINS];
    { int i; for (i = 0; i < count; i++) {
        float r = amps[2 * (start + i)];
        float im = amps[2 * (start + i) + 1];
        buf[i] = r * r + im * im;
    } }
    return presto_median_lower(buf, count);
}

/* Zap one interval, matching PRESTO v6's in-memory zapbirds(). Returns 1 if it
 * changed bins, 0 if the interval was skipped. */
static int zap_one(float *amps, long long namps, double lobin, double hibin, int constamp)
{
    long long ilobin = (long long)floor(lobin);
    long long ihibin = (long long)ceil(hibin);
    if (ilobin < 1) ilobin = 1;
    if (ihibin > namps) ihibin = namps;
    long long binstozap = ihibin - ilobin;
    if (binstozap <= 0) return 0;

    long long lostart = ilobin - ZAP_GUARDBINS - ZAP_MEDIANBINS;
    long long histart = ihibin + ZAP_GUARDBINS;
    int uselo = (lostart >= 1);
    int usehi = (histart + ZAP_MEDIANBINS <= namps);

    if (!uselo && !usehi) return 0;

    float medpow = 0.0f;
    int numsides = 0;
    if (uselo) {
        medpow += median_power(amps, namps, lostart, ZAP_MEDIANBINS);
        numsides++;
    }
    if (usehi) {
        medpow += median_power(amps, namps, histart, ZAP_MEDIANBINS);
        numsides++;
    }
    medpow /= (float)numsides;
    float meanpow = (float)(medpow / -log(0.5));

    if (constamp) {
        float avgamp = sqrtf(meanpow);
        for (long long i = ilobin; i < ihibin; i++) {
            amps[2 * i] = avgamp;
            amps[2 * i + 1] = 0.0f;
        }
    } else {
        if (!g_zap_rng_initialized) {
            zap_reset_rng(ZAPSEED);
        }
        for (long long i = ilobin; i < ihibin; i++) {
            double amp = sqrt(zap_mt19937_exponential(&g_zap_rng, meanpow));
            double phase = TWOPI * zap_mt19937_uniform(&g_zap_rng);
            amps[2 * i] = (float)(amp * cos(phase));
            amps[2 * i + 1] = (float)(amp * sin(phase));
        }
    }
    return 1;
}

int zaplist_read(const char *path, ZapList *z)
{
    memset(z, 0, sizeof(*z));
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[1024];
    int cap = 0;
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        if (*p == '\n' || *p == '\r' || *p == '\0') continue;
        if (*p == '#') continue;
        int bary = 0;
        if (*p == 'B') { bary = 1; p++; }
        double freq = 0.0, width = 0.0;
        if (sscanf(p, "%lf %lf", &freq, &width) != 2) continue;
        if (!(freq > 0.0) || !(width > 0.0)) continue;
        if (z->n == cap) {
            cap = cap ? cap * 2 : 32;
            z->v = (ZapBird *)realloc(z->v, (size_t)cap * sizeof(ZapBird));
        }
        z->v[z->n].freq = freq;
        z->v[z->n].width = width;
        z->v[z->n].bary = bary;
        z->n++;
    }
    fclose(f);
    return 0;
}

void zaplist_free(ZapList *z)
{
    free(z->v);
    memset(z, 0, sizeof(*z));
}

int zaplist_apply_mode(const ZapList *z, FFTFile *ft, double baryv, int constamp)
{
    if (!z || z->n <= 0) return 0;
    ZapBin *bins = (ZapBin *)malloc((size_t)z->n * sizeof(ZapBin));
    if (!bins) return -1;
    { int i; for (i = 0; i < z->n; i++) {
        double scale = z->v[i].bary ? 1.0 : (1.0 + baryv);
        double f = z->v[i].freq;
        double w = z->v[i].width;
        double r0 = f * ft->T * scale;
        /* If width >= 1.0, it is specified in Fourier bins (standard in warp_gffa birdie files);
         * otherwise it is in Hz. */
        double half_w = (w >= 1.0) ? (0.5 * w) : (0.5 * w * ft->T * scale);
        double lo = r0 - half_w;
        double hi = r0 + half_w;
        if (hi - lo < 1.0) {
            double mid = 0.5 * (hi + lo);
            lo = mid - 0.5;
            hi = mid + 0.5;
        }
        bins[i].lobin = lo;
        bins[i].hibin = hi;
    } }
    qsort(bins, (size_t)z->n, sizeof(ZapBin), zapbin_cmp);

    long long hibin_limit = ft->N / 2;
    if (hibin_limit > ft->namps) hibin_limit = ft->namps;
    int applied = 0;
    { int i; for (i = 0; i < z->n; i++) {
        if (bins[i].lobin >= (double)hibin_limit) break;
        if (bins[i].hibin >= (double)hibin_limit)
            bins[i].hibin = (double)(hibin_limit - 1);
        applied += zap_one(ft->amps, ft->namps, bins[i].lobin, bins[i].hibin, constamp);
    } }
    free(bins);
    return applied;
}

int zaplist_apply(const ZapList *z, FFTFile *ft, double baryv)
{
    /* Default to PRESTO v6 synthesized noise (constamp = 0) */
    return zaplist_apply_mode(z, ft, baryv, 0);
}
