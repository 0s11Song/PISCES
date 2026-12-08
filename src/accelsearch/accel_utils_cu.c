/*
 * PISCES acceleration search: CUDA frequency-slice and template preparation
 * Copyright (c) 2026 PISCES contributors (PISCES modifications).
 * Based on PRESTO/PrestoZL.
 * Copyright (c) 2024 Zhejiang Lab (inherited implementation).
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 *
 */

#include "accel.h"
#include "cuda_runtime.h"
#include "cuda_helper.h"
#include "accel_nvtx.h"
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <assert.h>

#define NEAREST_INT(x) (int)(x < 0 ? x - 0.5 : x + 0.5)
#define CUDA_MALLOC_TYPED(ptr, size) \
    CUDA_CHECK(cudaMalloc((void **)(ptr), (size)))
#define CUDA_MALLOC_MANAGED_TYPED(ptr, size) \
    CUDA_CHECK(cudaMallocManaged((void **)(ptr), (size), cudaMemAttachGlobal))
#define CUDA_MALLOC_ASYNC_TYPED(ptr, size, stream) \
    CUDA_CHECK(cudaMallocAsync((void **)(ptr), (size), (stream)))

#ifndef ACCEL_FFT_ACCUMULATE_TASK_DEFINED
#define ACCEL_FFT_ACCUMULATE_TASK_DEFINED
typedef struct
{
    int fftlen;
    int binoffset;
    int batch_size;
    int ws_len;
    int zs_len;
    int numrs;
    int wlo;
    int harm_slot_index;
    long long fft_base;
    fcomplex *pdata;
    fcomplex *fkern;
    unsigned short *rinds;
    unsigned short *zinds;
} AccelFftAccumulateTask;
#endif

#ifndef ACCEL_FFT_PRE_TILE_DEFINED
#define ACCEL_FFT_PRE_TILE_DEFINED
typedef struct
{
    int task_idx;
    int b;
    int w;
    int ztile;
} AccelFftPreTile;
#endif

static void prefetch_to_current_device(const void *ptr, size_t bytes, cudaStream_t stream)
{
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
#if CUDART_VERSION >= 13000
    struct cudaMemLocation location = {0};
    location.type = cudaMemLocationTypeDevice;
    location.id = device;
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, bytes, location, 0, stream));
#else
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, bytes, device, stream));
#endif
}

static int accel_padded_powers_enabled_cu(void)
{
    static int initialized = 0;
    static int enabled = 1;

    if (!initialized)
    {
        const char *env = getenv("ACCEL_PADDED_POWERS");
        enabled = !(env != NULL && env[0] != '\0' && strcmp(env, "0") == 0);
        initialized = 1;
    }
    return enabled;
}

static int accel_fuse_spread_zero_enabled_cu(void)
{
    static int initialized = 0;
    static int enabled = 1;

    if (!initialized)
    {
        const char *env = getenv("ACCEL_FUSE_SPREAD_ZERO");
        enabled = !(env != NULL && env[0] != '\0' && strcmp(env, "0") == 0);
        initialized = 1;
    }
    return enabled;
}

unsigned short **inds_array;
static int inds_array_count;
static size_t *inds_array_bytes;

/* One cached map per subharmonic slot.  The buffer is owned by inds_array,
 * so invalidate its key whenever the slot is reallocated or overwritten. */
typedef struct
{
    double rlo;
    int corr_uselen;
    int stage;
    int phase;
    int rows;
} accel_rinds_cache_entry_t;

static accel_rinds_cache_entry_t *rinds_cache;
static float **powers_slot_array;
static size_t *powers_slot_bytes;
void free_inds_array(void);

/* Double-buffer pipe offset for powers_slot_array.
 * When dual-stream fuse overlap is active, even chunks use offset 0
 * and odd chunks use offset = single_loop, so that fuse_search on
 * sub_stream reads from the previous chunk's powers while the next
 * chunk's subharm computation writes to a separate set.
 */
static int g_powers_pipe_offset = 0;

void set_powers_pipe_offset(int offset)
{
    g_powers_pipe_offset = offset;
}

int get_powers_pipe_offset(void)
{
    return g_powers_pipe_offset;
}

typedef struct
{
    const subharminfo *shi;
    int numharm;
    int harmnum;
    int fundamental_numzs;
    int fundamental_zlo;
    int subharmonic_zlo;
    unsigned short *zinds_dev;
    size_t zinds_bytes;
} accel_zinds_cache_entry_t;

static accel_zinds_cache_entry_t *zinds_cache;
static int zinds_cache_count;
static int zinds_cache_capacity;

static inline int calc_required_z(double harm_fract, double zfull);
static inline int index_from_z(double z, double loz);

typedef struct
{
    fcomplex *data_dev;
    size_t data_bytes;
    fcomplex *pdata_dev;
    size_t pdata_bytes;
    long long *lobin_array_host;
    size_t lobin_host_bytes;
    long long *lobin_dev;
    size_t lobin_dev_bytes;
    double *fullrlo_dev;
    size_t fullrlo_dev_bytes;
    float *powers_dev;
    size_t powers_bytes;
    float *local_powers_dev;
    size_t local_powers_bytes;
    double *norms_dev;
    size_t norms_bytes;
    int *idx_array_host;
    size_t idx_host_bytes;
    double *fullrlo_array_host;
    size_t fullrlo_host_bytes;
    fcomplex **fft_ptrs_host;
    size_t fft_ptrs_host_bytes;
    fcomplex **fft_ptrs_dev;
    size_t fft_ptrs_dev_bytes;
    fcomplex *many_fft_dev;
    size_t many_fft_dev_bytes;
} accel_subharm_workspace_t;

static accel_subharm_workspace_t g_subharm_workspace = {0};

static void ensure_workspace_device_buffer(void **ptr, size_t *capacity_bytes,
                                           size_t required_bytes, cudaStream_t stream)
{
    if (required_bytes == 0 || *capacity_bytes >= required_bytes)
        return;

    if (*ptr != NULL)
        CUDA_CHECK(cudaFreeAsync(*ptr, stream));

    CUDA_CHECK(cudaMallocAsync(ptr, required_bytes, stream));
    *capacity_bytes = required_bytes;
}

static void ensure_workspace_host_buffer(void **ptr, size_t *capacity_bytes,
                                         size_t required_bytes)
{
    if (required_bytes == 0 || *capacity_bytes >= required_bytes)
        return;

    if (*ptr != NULL)
        CUDA_CHECK(cudaFreeHost(*ptr));

    CUDA_CHECK(cudaMallocHost(ptr, required_bytes));
    *capacity_bytes = required_bytes;
}

static unsigned short *get_zinds_device_cache(subharminfo *shi,
                                              int fundamental_zlo,
                                              int fundamental_numzs,
                                              double harm_fract,
                                              int subharmonic_zlo,
                                              cudaStream_t stream)
{
    size_t bytes = (size_t)fundamental_numzs * sizeof(unsigned short);

    for (int ii = 0; ii < zinds_cache_count; ii++)
    {
        accel_zinds_cache_entry_t *entry = &zinds_cache[ii];
        if (entry->shi == shi &&
            entry->numharm == shi->numharm &&
            entry->harmnum == shi->harmnum &&
            entry->fundamental_numzs == fundamental_numzs &&
            entry->fundamental_zlo == fundamental_zlo &&
            entry->subharmonic_zlo == subharmonic_zlo)
        {
            return entry->zinds_dev;
        }
    }

    if (zinds_cache_count == zinds_cache_capacity)
    {
        int next_capacity = zinds_cache_capacity == 0 ? 32 : zinds_cache_capacity * 2;
        accel_zinds_cache_entry_t *next_cache =
            (accel_zinds_cache_entry_t *)realloc(zinds_cache,
                                                 (size_t)next_capacity * sizeof(*zinds_cache));
        if (next_cache == NULL)
        {
            fprintf(stderr, "Failed to grow accelsearch zinds cache\n");
            exit(EXIT_FAILURE);
        }
        zinds_cache = next_cache;
        zinds_cache_capacity = next_capacity;
    }

    accel_zinds_cache_entry_t *entry = &zinds_cache[zinds_cache_count++];
    memset(entry, 0, sizeof(*entry));
    entry->shi = shi;
    entry->numharm = shi->numharm;
    entry->harmnum = shi->harmnum;
    entry->fundamental_numzs = fundamental_numzs;
    entry->fundamental_zlo = fundamental_zlo;
    entry->subharmonic_zlo = subharmonic_zlo;
    entry->zinds_bytes = bytes;
    CUDA_CHECK(cudaMallocManaged((void **)&entry->zinds_dev, bytes,
                                 cudaMemAttachGlobal));
    for (int ii = 0; ii < fundamental_numzs; ii++)
    {
        double zz = fundamental_zlo + ii * ACCEL_DZ;
        double subz = calc_required_z(harm_fract, zz);
        entry->zinds_dev[ii] =
            (unsigned short)index_from_z(subz, subharmonic_zlo);
    }
    prefetch_to_current_device(entry->zinds_dev, entry->zinds_bytes, stream);
    return entry->zinds_dev;
}

static void ensure_inds_buffer(int idx, size_t required_bytes, cudaStream_t stream)
{
    if (required_bytes == 0 || inds_array_bytes[idx] >= required_bytes)
        return;

    if (inds_array[idx] != NULL)
        CUDA_CHECK(cudaFreeAsync(inds_array[idx], stream));

    CUDA_CHECK(cudaMallocAsync((void **)&inds_array[idx], required_bytes, stream));
    inds_array_bytes[idx] = required_bytes;
    rinds_cache[idx].rows = 0;
}

static void ensure_powers_slot_buffer(int idx, size_t required_bytes,
                                      cudaStream_t stream)
{
    if (required_bytes == 0 || powers_slot_bytes[idx] >= required_bytes)
        return;

    if (powers_slot_array[idx] != NULL)
        CUDA_CHECK(cudaFreeAsync(powers_slot_array[idx], stream));

    CUDA_CHECK(cudaMallocAsync((void **)&powers_slot_array[idx], required_bytes,
                               stream));
    powers_slot_bytes[idx] = required_bytes;
}

void init_inds_array(int size)
{
    if (inds_array != NULL)
    {
        if (inds_array_count == size)
            return;
        free_inds_array();
    }

    inds_array_count = size;
    inds_array = (unsigned short **)malloc(size * sizeof(unsigned short *));
    inds_array_bytes = (size_t *)calloc((size_t)size, sizeof(size_t));
    rinds_cache = calloc((size_t)size, sizeof(*rinds_cache));
    powers_slot_array = (float **)malloc(size * sizeof(float *));
    powers_slot_bytes = (size_t *)calloc((size_t)size, sizeof(size_t));
    for (int i = 0; i < size; i++)
    {
        inds_array[i] = NULL;
        powers_slot_array[i] = NULL;
    }
}

void free_inds_array()
{
    if (inds_array != NULL)
    {
        for (int i = 0; inds_array_bytes != NULL && i < inds_array_count; i++)
        {
            if (inds_array[i] != NULL)
                CUDA_CHECK(cudaFree(inds_array[i]));
        }
    }
    if (powers_slot_array != NULL)
    {
        for (int i = 0; powers_slot_bytes != NULL && i < inds_array_count; i++)
        {
            if (powers_slot_array[i] != NULL)
                CUDA_CHECK(cudaFree(powers_slot_array[i]));
        }
    }
    free(inds_array_bytes);
    free(rinds_cache);
    rinds_cache = NULL;
    free(inds_array);
    free(powers_slot_bytes);
    free(powers_slot_array);
    if (zinds_cache != NULL)
    {
        for (int i = 0; i < zinds_cache_count; i++)
        {
            if (zinds_cache[i].zinds_dev != NULL)
                CUDA_CHECK(cudaFree(zinds_cache[i].zinds_dev));
        }
        free(zinds_cache);
    }
    inds_array_count = 0;
    inds_array_bytes = NULL;
    inds_array = NULL;
    powers_slot_bytes = NULL;
    powers_slot_array = NULL;
    zinds_cache = NULL;
    zinds_cache_count = 0;
    zinds_cache_capacity = 0;
}

// Structures to store multiple subharmonics
typedef struct
{
    int harm_fract;
    int subharmonic_wlo;
    unsigned short *subharmonic_zinds;
    unsigned short *subharmonic_rinds;
    float *subharmonic_powers;
    int subharmonic_numzs;
    int subharmonic_numrs;
} SubharmonicMap;

// Comparison function for comparing the index field of two SearchValue structures
int compare(const void *a, const void *b)
{
    const SearchValue *valueA = (const SearchValue *)a;
    const SearchValue *valueB = (const SearchValue *)b;

    if (valueA->index < valueB->index)
    {
        return -1;
    }
    else if (valueA->index > valueB->index)
    {
        return 1;
    }
    else
    {
        return 0;
    }
}

/* Return 2**n */
#define index_to_twon(n) (1 << n)

float ***gen_f3Darr_cu(long nhgts, long nrows, long ncols, cudaStream_t stream);

kernel **gen_kernmatrix_cu(int numz, int numw);

int try_fundamental_fft_callback(int fftlen, int binoffset, const ffdotpows_cu *fundamental,
                                 fcomplex *pdata, fcomplex *kernels, fcomplex *tmp, int batch,
                                 long long stride, cudaStream_t stream, int numharmstages, int allow_legacy);
void do_fft_batch(int fftlen, int binoffset, ffdotpows_cu *ffdot_array, subharminfo *shi, fcomplex *pdata_array, int *idx_array,
                  fcomplex *full_tmpdat_array, fcomplex *full_tmpout_array, int batch_size, fcomplex *fkern, cudaStream_t stream,
                  int padded_powers, long long plane_stride, int max_rs_len_hint);
void do_fft_batch_accumulate_to_fundamental(int fftlen, int binoffset, ffdotpows_cu *subharmonic_array, ffdotpows_cu *fundamental_array,
                                            fcomplex *pdata_array, fcomplex *full_tmpdat_array, int batch_size, fcomplex *fkern,
                                            int harm_slot_index, cudaStream_t stream);
void do_fft_grouped(AccelFftGroupTask *tasks_dev, int task_count, int fftlen,
                    fcomplex *tmp_array, long long total_ffts,
                    long long total_output, int max_task_ffts,
                    int max_task_output_pairs, cudaStream_t stream);
void do_fft_grouped_accumulate_stage(AccelFftAccumulateTask *tasks_dev,
                                     int task_count,
                                     AccelFftPreTile *tiles_dev,
                                     int group_count,
                                     const int *group_fftlen,
                                     const long long *group_tmp_base_elems,
                                     const long long *group_total_ffts,
                                     const int *group_tile_start,
                                     const int *group_tile_count,
                                     int batch_size,
                                     ffdotpows_cu *fundamental_array,
                                     fcomplex *tmp_array,
                                     cudaStream_t stream,
                                     cudaEvent_t pre_done_event,
                                     cudaEvent_t cufft_done_event,
                                     cudaEvent_t after_done_event,
                                     int stage,
                                     int numharmstages,
                                     SearchValue *search_results,
                                     unsigned long long int *search_nums,
                                     long long pre_size,
                                     int max_searchnum,
                                     int *too_large);
void build_rinds_batch_gpu(const double *fullrlo_array_dev, const long long *lobin_array_dev, int corr_uselen,
                           int binoffset, double harm_fract, unsigned short *rinds_out,
                           int batch_size, cudaStream_t stream);
void prepare_grouped_subharm_metadata_gpu(const AccelFftAccumulateTask *tasks,
    int task_count, int stage, double obs_rlo, int batch_start_index,
    int corr_uselen, double *fullrlo, long long *lobins, int batch_size,
    cudaStream_t stream);
void build_grouped_rinds_gpu(const AccelFftAccumulateTask *tasks,
    int task_count, int stage, const double *fullrlo, const long long *lobins,
    int corr_uselen, int batch_size, unsigned int rebuild_mask, cudaStream_t stream);
void spread_no_pad_batch_gpu(const fcomplex *data_array, int numdata, fcomplex *result_array,
                             int numresult, int numbetween, int batch_size, cudaStream_t stream);
void spread_no_pad_zero_batch_gpu(const fcomplex *data_array, int numdata, fcomplex *result_array,
                                  int numresult, int numbetween, int batch_size, cudaStream_t stream);
void forward_fft_batch(int fftlen, fcomplex *pdata_array, int batch_size, cudaStream_t stream);
void extract_fourier_amplitudes_batch_gpu(const fcomplex *fft_data, long long fft_lobin, long long fft_numbins,
                                          const long long *lobin_array, int numbins, fcomplex *out, int batch_size,
                                          cudaStream_t stream);
void extract_fourier_amplitudes_batch_power_gpu(const fcomplex *fft_data, long long fft_lobin,
                                                long long fft_numbins,
                                                const long long *lobin_array,
                                                int numbins, fcomplex *out, float *powers,
                                                int batch_size, cudaStream_t stream);
void extract_fourier_amplitudes_batch_many_gpu(const fcomplex *const *fft_data,
                                               long long fft_lobin,
                                               long long fft_numbins,
                                               const long long *lobin_array,
                                               int numbins, fcomplex *out,
                                               int total_batch,
                                               int batch_per_file,
                                               cudaStream_t stream);
void extract_fourier_amplitudes_batch_many_power_gpu(const fcomplex *const *fft_data,
                                                     long long fft_lobin,
                                                     long long fft_numbins,
                                                     const long long *lobin_array,
                                                     int numbins, fcomplex *out,
                                                     float *powers,
                                                     int total_batch,
                                                     int batch_per_file,
                                                     cudaStream_t stream);
void prepare_median_spread_gpu(const fcomplex *fft, long long lobin, long long numbins,
                               const long long *lobins, int numdata, fcomplex *out,
                               int batch_size, cudaStream_t stream);
void normalize_fourier_amplitudes_batch_gpu(fcomplex *data_array, int numdata, int batch_size, float nph, int norm_type,
                                            float *powers_work, float *local_powers_work, double *norms_work,
                                            cudaStream_t stream, int powers_precomputed);
void prepare_subharm_batch_metadata_gpu(double obs_rlo, int batch_start_index,
                                        int corr_uselen, int binoffset,
                                        double harm_fract, double *fullrlo_out,
                                        long long *lobin_out, int batch_size,
                                        cudaStream_t stream);
void prepare_subharm_batch_metadata_many_gpu(double obs_rlo,
                                             int batch_start_index,
                                             int corr_uselen, int binoffset,
                                             double harm_fract,
                                             double *fullrlo_out,
                                             long long *lobin_out,
                                             int total_batch,
                                             int batch_per_file,
                                             cudaStream_t stream);

static void ensure_accelobs_fft_on_gpu(accelobs *obs, cudaStream_t stream)
{
    if (obs->fft_gpu || !(obs->mmap_file || obs->dat_input) || obs->fft == NULL)
    {
        return;
    }

    CUDA_CHECK(cudaMalloc((void **)&obs->fft_gpu, (size_t)(sizeof(fcomplex) * obs->numbins)));
    CUDA_CHECK(cudaMemcpyAsync(obs->fft_gpu, obs->fft,
                               (size_t)(sizeof(fcomplex) * obs->numbins),
                               cudaMemcpyHostToDevice, stream));
}

void ensure_accelobs_fft_cache_on_gpu(accelobs *obs, cudaStream_t stream)
{
    ensure_accelobs_fft_on_gpu(obs, stream);
}

void free_accelobs_gpu_cache(accelobs *obs)
{
    if (obs->fft_gpu)
    {
        CUDA_CHECK(cudaFree(obs->fft_gpu));
        obs->fft_gpu = NULL;
    }
}

void prepare_accelobs_fft_many_on_gpu(accelobs *obs_list, int file_count,
                                      cudaStream_t stream)
{
    accelobs *obs0 = &obs_list[0];

    ensure_workspace_host_buffer((void **)&g_subharm_workspace.fft_ptrs_host,
                                 &g_subharm_workspace.fft_ptrs_host_bytes,
                                 (size_t)sizeof(fcomplex *) *
                                     (size_t)file_count);
    ensure_workspace_device_buffer((void **)&g_subharm_workspace.fft_ptrs_dev,
                                   &g_subharm_workspace.fft_ptrs_dev_bytes,
                                   (size_t)sizeof(fcomplex *) *
                                       (size_t)file_count,
                                   stream);
    ensure_workspace_device_buffer((void **)&g_subharm_workspace.many_fft_dev,
                                   &g_subharm_workspace.many_fft_dev_bytes,
                                   (size_t)sizeof(fcomplex) *
                                       (size_t)obs0->numbins *
                                       (size_t)file_count,
                                   stream);

    for (int file_idx = 0; file_idx < file_count; file_idx++)
    {
        g_subharm_workspace.fft_ptrs_host[file_idx] =
            g_subharm_workspace.many_fft_dev +
            (size_t)file_idx * (size_t)obs0->numbins;
        CUDA_CHECK(cudaMemcpyAsync(
            g_subharm_workspace.fft_ptrs_host[file_idx],
            obs_list[file_idx].fft,
            (size_t)sizeof(fcomplex) * (size_t)obs0->numbins,
            cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(g_subharm_workspace.fft_ptrs_dev,
                               g_subharm_workspace.fft_ptrs_host,
                               (size_t)sizeof(fcomplex *) *
                                   (size_t)file_count,
                               cudaMemcpyHostToDevice, stream));
}

long long timeInMilliseconds(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return (((long long)tv.tv_sec) * 1000) + (tv.tv_usec / 1000);
}

/* Return x such that 2**x = n */
static inline int twon_to_index(int n)
{
    int x = 0;

    while (n > 1)
    {
        n >>= 1;
        x++;
    }
    return x;
}

static inline double calc_required_r(double harm_fract, double rfull)
/* Calculate the 'r' you need for subharmonic  */
/* harm_fract = harmnum / numharm if the       */
/* 'r' at the fundamental harmonic is 'rfull'. */
{
    return rint(ACCEL_RDR * rfull * harm_fract) * ACCEL_DR;
}

static inline int calc_required_z(double harm_fract, double zfull)
/* Calculate the 'z' you need for subharmonic  */
/* harm_fract = harmnum / numharm if the       */
/* 'z' at the fundamental harmonic is 'zfull'. */
{
    return NEAREST_INT(ACCEL_RDZ * zfull * harm_fract) * ACCEL_DZ;
}

static inline int calc_required_w(double harm_fract, double wfull)
/* Calculate the maximum 'w' needed for the given subharmonic  */
/* harm_fract = harmnum / numharm if the       */
/* 'w' at the fundamental harmonic is 'wfull'. */
{
    return NEAREST_INT(ACCEL_RDW * wfull * harm_fract) * ACCEL_DW;
}

static int abs_int_cu(int value)
{
    return value < 0 ? -value : value;
}

static void calc_subharmonic_wspan_cu(double harm_fract, int full_wlo,
                                      int full_numws, int *subw_lo,
                                      int *subw_count)
{
    int full_whi = full_wlo + (full_numws - 1) * ACCEL_DW;
    int lo = calc_required_w(harm_fract, full_wlo);
    int hi = calc_required_w(harm_fract, full_whi);

    if (hi < lo)
    {
        int tmp = lo;
        lo = hi;
        hi = tmp;
    }
    *subw_lo = lo;
    *subw_count = (hi - lo) / ACCEL_DW + 1;
}

static void calc_subharmonic_zspan_cu(double harm_fract, int full_zlo,
                                      int full_numzs, int *subz_lo,
                                      int *subz_count)
{
    int full_zhi = full_zlo + (full_numzs - 1) * ACCEL_DZ;
    int lo = calc_required_z(harm_fract, full_zlo);
    int hi = calc_required_z(harm_fract, full_zhi);

    if (hi < lo)
    {
        int tmp = lo;
        lo = hi;
        hi = tmp;
    }
    *subz_lo = lo;
    *subz_count = (hi - lo) / ACCEL_DZ + 1;
}

static inline int index_from_r(double r, double lor)
/* Return an index for a Fourier Freq given an array that */
/* has stepsize ACCEL_DR and low freq 'lor'.              */
{
    return (int)((r - lor) * ACCEL_RDR + DBLCORRECT);
}

static inline int index_from_z(double z, double loz)
/* Return an index for a Fourier Fdot given an array that */
/* has stepsize ACCEL_DZ and low freq dot 'loz'.              */
{
    return (int)((z - loz) * ACCEL_RDZ + DBLCORRECT);
}

static inline int index_from_w(double w, double low)
/* Return an index for a Fourier Fdotdot given an array that */
/* has stepsize ACCEL_DW and low freq dotdot 'low'.              */
{
    return (int)((w - low) * ACCEL_RDW + DBLCORRECT);
}

static fcomplex *gen_cvect_cu(long length)
{
    fcomplex *v;

    CUDA_MALLOC_MANAGED_TYPED(&v, (size_t)(sizeof(fcomplex) * length));

    return v;
}

static int calc_fftlen(int numharm, int harmnum, int max_zfull, int max_wfull, accelobs *obs)
/* The fft length needed to properly process a subharmonic */
{
    int bins_needed, end_effects;
    double harm_fract;

    harm_fract = (double)harmnum / (double)numharm;
    bins_needed = (int)ceil(obs->corr_uselen * harm_fract) + 2;
    end_effects = 2 * ACCEL_NUMBETWEEN *
                  w_resp_halfwidth(calc_required_z(harm_fract, max_zfull),
                                   calc_required_w(harm_fract, max_wfull), LOWACC);
    return next_good_fftlen(bins_needed + end_effects);
}

static void init_kernel(int z, int w, int fftlen, kernel *kern)
{
    int numkern;
    fcomplex *tempkern;

    kern->z = z;
    kern->w = w;
    kern->fftlen = fftlen;
    kern->numbetween = ACCEL_NUMBETWEEN;
    kern->kern_half_width = w_resp_halfwidth((double)z, (double)w, LOWACC);
    numkern = 2 * kern->numbetween * kern->kern_half_width;
    kern->numgoodbins = kern->fftlen - numkern;
    kern->data = gen_cvect_cu(kern->fftlen);
    tempkern = gen_w_response(0.0, kern->numbetween, kern->z, kern->w, numkern);
    place_complex_kernel(tempkern, numkern, kern->data, kern->fftlen);
    vect_free(tempkern);
    COMPLEXFFT(kern->data, kern->fftlen, -1);

    // pre fetch kern->data
    prefetch_to_current_device(kern->data,
                               (size_t)(sizeof(fcomplex) * kern->fftlen),
                               (cudaStream_t)0);
}

static void init_subharminfo_cu(int numharm, int harmnum, int zmax, int wmax, subharminfo *shi, accelobs *obs)
/* Note:  'zmax' is the overall maximum 'z' in the search while
          'wmax' is the overall maximum 'w' in the search       */
{
    int ii, jj, fftlen;
    int shared_zlo;
    double harm_fract;

    harm_fract = (double)harmnum / (double)numharm;
    shi->numharm = numharm;
    shi->harmnum = harmnum;
    shi->zmax = calc_required_z(harm_fract, zmax);
    shi->wmax = calc_required_w(harm_fract, wmax);
    shi->zlo = -shi->zmax;
    shi->wlo = -shi->wmax;
    shi->fundamental_zlo = NEAREST_INT(ACCEL_RDZ * obs->zlo) * ACCEL_DZ;
    shi->fundamental_numzs = obs->numz;
    if (numharm > 1)
    {
        CUDA_MALLOC_MANAGED_TYPED(&(shi->rinds),
                                  (size_t)(obs->corr_uselen * sizeof(unsigned short)));
        CUDA_MALLOC_MANAGED_TYPED(&(shi->zinds),
                                  (size_t)(obs->numz * sizeof(unsigned short)));
        shared_zlo = calc_required_z(harm_fract, obs->zlo);
        for (ii = 0; ii < obs->numz; ii++)
        {
            double zz = obs->zlo + ii * ACCEL_DZ;
            double subz = calc_required_z(harm_fract, zz);
            shi->zinds[ii] = (unsigned short)index_from_z(subz, shared_zlo);
        }
        prefetch_to_current_device(shi->zinds,
                                   (size_t)(obs->numz * sizeof(unsigned short)),
                                   (cudaStream_t)0);
    }
    if (numharm == 1 && harmnum == 1)
        fftlen = obs->fftlen;
    else
        fftlen = calc_fftlen(numharm, harmnum, zmax, wmax, obs);
    shi->numkern_zdim = (shi->zmax / ACCEL_DZ) * 2 + 1;
    shi->numkern_wdim = (shi->wmax / ACCEL_DW) * 2 + 1;
    shi->numkern = shi->numkern_zdim * shi->numkern_wdim;
    /* Allocate 2D array of kernels, with dimensions being z and w */
    shi->kern = gen_kernmatrix_cu(shi->numkern_zdim, shi->numkern_wdim);

    /* Actually append kernels to each array element */
    for (ii = 0; ii < shi->numkern_wdim; ii++)
    {
        for (jj = 0; jj < shi->numkern_zdim; jj++)
        {
            init_kernel(-shi->zmax + jj * ACCEL_DZ,
                        -shi->wmax + ii * ACCEL_DW, fftlen, &shi->kern[ii][jj]);
        }
    }
}

static void init_subharminfo_cu_tile(int numharm, int harmnum,
                                     int full_zlo, int full_numzs,
                                     int full_wlo, int full_numws,
                                     subharminfo *shi, accelobs *obs)
{
    int ii, jj, fftlen;
    int subz_lo;
    int subz_count;
    int subw_lo;
    int subw_count;
    int max_half_width = 0;
    double harm_fract = (double)harmnum / (double)numharm;

    calc_subharmonic_zspan_cu(harm_fract, full_zlo, full_numzs,
                              &subz_lo, &subz_count);
    calc_subharmonic_wspan_cu(harm_fract, full_wlo, full_numws,
                              &subw_lo, &subw_count);
    shi->numharm = numharm;
    shi->harmnum = harmnum;
    shi->zmax = MAX(abs_int_cu(subz_lo),
                    abs_int_cu(subz_lo + (subz_count - 1) * ACCEL_DZ));
    shi->wmax = MAX(abs_int_cu(subw_lo),
                    abs_int_cu(subw_lo + (subw_count - 1) * ACCEL_DW));
    shi->zlo = subz_lo;
    shi->wlo = subw_lo;
    shi->fundamental_zlo = full_zlo;
    shi->fundamental_numzs = full_numzs;
    if (numharm > 1)
    {
        CUDA_MALLOC_MANAGED_TYPED(&(shi->rinds),
                                  (size_t)(obs->corr_uselen * sizeof(unsigned short)));
        CUDA_MALLOC_MANAGED_TYPED(&(shi->zinds),
                                  (size_t)(full_numzs * sizeof(unsigned short)));
        for (ii = 0; ii < full_numzs; ii++)
        {
            double zz = full_zlo + ii * ACCEL_DZ;
            double subz = calc_required_z(harm_fract, zz);
            shi->zinds[ii] = (unsigned short)index_from_z(subz, subz_lo);
        }
        prefetch_to_current_device(shi->zinds,
                                   (size_t)(full_numzs * sizeof(unsigned short)),
                                   (cudaStream_t)0);
    }
    if (numharm == 1 && harmnum == 1)
        fftlen = obs->fftlen;
    else
        fftlen = calc_fftlen(numharm, harmnum, (int)obs->zhi,
                             (int)obs->whi, obs);
    shi->numkern_zdim = subz_count;
    shi->numkern_wdim = subw_count;
    shi->numkern = shi->numkern_zdim * shi->numkern_wdim;
    shi->kern = gen_kernmatrix_cu(shi->numkern_zdim, shi->numkern_wdim);

    for (ii = 0; ii < shi->numkern_wdim; ii++)
    {
        int ww = subw_lo + ii * ACCEL_DW;
        for (jj = 0; jj < shi->numkern_zdim; jj++)
        {
            int zz = subz_lo + jj * ACCEL_DZ;
            init_kernel(zz, ww, fftlen, &shi->kern[ii][jj]);
            if (shi->kern[ii][jj].kern_half_width > max_half_width)
                max_half_width = shi->kern[ii][jj].kern_half_width;
        }
    }
    shi->kern[0][0].kern_half_width = max_half_width;
    shi->kern[0][0].numgoodbins =
        fftlen - 2 * ACCEL_NUMBETWEEN * max_half_width;
}

static void init_subharminfo_cu_wspan(int numharm, int harmnum, int zmax,
                                      int full_wlo, int full_numws,
                                      subharminfo *shi, accelobs *obs)
{
    int full_zlo = NEAREST_INT(ACCEL_RDZ * obs->zlo) * ACCEL_DZ;
    (void)zmax;
    init_subharminfo_cu_tile(numharm, harmnum, full_zlo, obs->numz,
                             full_wlo, full_numws, shi, obs);
}

float *gen_f3Darr_flat(long nhgts, long nrows, long ncols, cudaStream_t main_stream)
{
    float *c;

    CUDA_MALLOC_ASYNC_TYPED(&c,
                            (size_t)(nhgts * nrows * ncols * sizeof(float)),
                            main_stream);

    return c;
}

void free_ffdotpows_cu(ffdotpows *ffd,
                       cudaStream_t sub_stream)
{
    CUDA_CHECK(cudaFreeAsync(ffd->powers, sub_stream));
    free(ffd);
}

void free_ffdotpows_cu_batch(ffdotpows_cu *ffd_array, int batch_size,
                             cudaStream_t sub_stream)
{
    (void)ffd_array;
    (void)batch_size;
    (void)sub_stream;
}

void free_subharmonic_cu_batch(SubharmonicMap *ffd_array, int batch_size, int num_expand,
                               cudaStream_t sub_stream)
{
    (void)ffd_array;
    (void)batch_size;
    (void)num_expand;
    (void)sub_stream;
}

void free_subharminfo_cu(subharminfo *shi)
{
    int ii, jj;

    for (ii = 0; ii < shi->numkern_wdim; ii++)
    {
        for (jj = 0; jj < shi->numkern_zdim; jj++)
        {
            CUDA_CHECK(cudaFree((&shi->kern[ii][jj])->data));
        }
    }

    if (shi->numharm > 1)
    {
        CUDA_CHECK(cudaFree(shi->rinds));
        CUDA_CHECK(cudaFree(shi->zinds));
    }

    CUDA_CHECK(cudaFree(shi->kern[0]));
    CUDA_CHECK(cudaFree(shi->kern));
}

void free_subharminfos_cu(accelobs *obs, subharminfo **shis)
{
    int ii, jj, harmtosum;

    /* Free the sub-harmonics */
    if (!obs->inmem)
    {
        for (ii = 1; ii < obs->numharmstages; ii++)
        {
            harmtosum = index_to_twon(ii);
            for (jj = 1; jj < harmtosum; jj += 2)
            {
                free_subharminfo_cu(&shis[ii][jj - 1]);
            }
            free(shis[ii]);
        }
    }

    /* Free the fundamental */
    free_subharminfo_cu(&shis[0][0]);
    free(shis[0]);
    /* Free the container */
    free(shis);
}

subharminfo **create_subharminfos_cu_tile(accelobs *obs,
                                          int fundamental_zlo,
                                          int fundamental_numzs,
                                          int fundamental_wlo,
                                          int fundamental_numws);

subharminfo **create_subharminfos_cu(accelobs *obs)
{
    double kern_ram_use = 0;
    int ii, jj, harmtosum, fftlen;
    subharminfo **shis;

    shis = (subharminfo **)malloc(obs->numharmstages * sizeof(subharminfo *));
    /* Prep the fundamental (actually, the highest harmonic) */
    shis[0] = (subharminfo *)malloc(2 * sizeof(subharminfo));
    init_subharminfo_cu(1, 1, (int)obs->zhi, (int)obs->whi, &shis[0][0], obs);
    fftlen = obs->fftlen;
    kern_ram_use += shis[0][0].numkern * fftlen * sizeof(fcomplex); // in Bytes
    if (obs->numw)
        printf("  Harm  1/1 : %5d kernels, %4d < z < %-4d and %5d < w < %-5d (%5d pt FFTs)\n",
               shis[0][0].numkern, -shis[0][0].zmax, shis[0][0].zmax,
               -shis[0][0].wmax, shis[0][0].wmax, fftlen);
    else
        printf("  Harm  1/1 : %5d kernels, %4d < z < %-4d (%d pt FFTs)\n",
               shis[0][0].numkern, -shis[0][0].zmax, shis[0][0].zmax, fftlen);
    /* Prep the sub-harmonics if needed */
    if (!obs->inmem)
    {
        for (ii = 1; ii < obs->numharmstages; ii++)
        {
            harmtosum = index_to_twon(ii);
            shis[ii] = (subharminfo *)malloc(harmtosum * sizeof(subharminfo));
            for (jj = 1; jj < harmtosum; jj += 2)
            {
                init_subharminfo_cu(harmtosum, jj, (int)obs->zhi,
                                    (int)obs->whi, &shis[ii][jj - 1], obs);
                fftlen = calc_fftlen(harmtosum, jj, (int)obs->zhi, (int)obs->whi, obs);
                kern_ram_use += shis[ii][jj - 1].numkern * fftlen * sizeof(fcomplex); // in Bytes
                if (obs->numw)
                    printf("  Harm %2d/%-2d: %5d kernels, %4d < z < %-4d and %5d < w < %-5d (%5d pt FFTs)\n",
                           jj, harmtosum, shis[ii][jj - 1].numkern,
                           -shis[ii][jj - 1].zmax, shis[ii][jj - 1].zmax,
                           -shis[ii][jj - 1].wmax, shis[ii][jj - 1].wmax, fftlen);
                else
                    printf("  Harm %2d/%-2d: %5d kernels, %4d < z < %-4d (%d pt FFTs)\n",
                           jj, harmtosum, shis[ii][jj - 1].numkern,
                           -shis[ii][jj - 1].zmax, shis[ii][jj - 1].zmax, fftlen);
            }
        }
    }
    printf("Total RAM used by correlation kernels:  %.3f GB\n", kern_ram_use / (1 << 30));
    return shis;
}

subharminfo **create_subharminfos_cu_wtile(accelobs *obs,
                                           int fundamental_wlo,
                                           int fundamental_numws)
{
    int fundamental_zlo = NEAREST_INT(ACCEL_RDZ * obs->zlo) * ACCEL_DZ;

    return create_subharminfos_cu_tile(obs, fundamental_zlo, obs->numz,
                                       fundamental_wlo, fundamental_numws);
}

subharminfo **create_subharminfos_cu_tile(accelobs *obs,
                                          int fundamental_zlo,
                                          int fundamental_numzs,
                                          int fundamental_wlo,
                                          int fundamental_numws)
{
    int ii, jj, harmtosum;
    subharminfo **shis;

    shis = (subharminfo **)malloc(obs->numharmstages * sizeof(subharminfo *));
    shis[0] = (subharminfo *)malloc(2 * sizeof(subharminfo));
    init_subharminfo_cu_tile(1, 1, fundamental_zlo, fundamental_numzs,
                             fundamental_wlo, fundamental_numws,
                             &shis[0][0], obs);

    if (!obs->inmem)
    {
        for (ii = 1; ii < obs->numharmstages; ii++)
        {
            harmtosum = index_to_twon(ii);
            shis[ii] = (subharminfo *)malloc((size_t)harmtosum *
                                             sizeof(subharminfo));
            for (jj = 1; jj < harmtosum; jj += 2)
            {
                init_subharminfo_cu_tile(harmtosum, jj, fundamental_zlo,
                                         fundamental_numzs, fundamental_wlo,
                                         fundamental_numws,
                                         &shis[ii][jj - 1], obs);
            }
        }
    }
    return shis;
}

void deep_copy_ffdotpows_cpu2cu(ffdotpows_cu *ffdot, int corr_uselen,
                                unsigned short *inds, unsigned short *zinds_dev,
                                int b)
{
    // rinds are now generated directly into the device-side inds buffer.
    ffdot->rinds = &inds[b * corr_uselen];
    // zinds are invariant for this subharminfo and live in managed GPU memory.
    ffdot->zinds = zinds_dev;
}

fcomplex *fkern_host_to_dev(subharminfo **subharminfs, int numharmstages, int **offset_array)
{
    int fkern_size = 0;
    int harm, harmtosum, stage;
    int numkern, fftlen;
    int offset_base = 0, offset_tmp;
    fcomplex *fkern_cpu;
    fcomplex *fkern_gpu;

    for (stage = 0; stage < numharmstages; stage++)
    {
        harmtosum = (stage == 0 ? 2 : 1 << stage);
        for (harm = 1; harm < harmtosum; harm += 2)
        {
            numkern = subharminfs[stage][harm - 1].numkern;
            fftlen = subharminfs[stage][harm - 1].kern[0][0].fftlen;
            offset_array[stage][harm - 1] = fkern_size;
            fkern_size = fkern_size + numkern * fftlen;
        }
    }

    fkern_cpu = (fcomplex *)malloc(sizeof(fcomplex) * fkern_size);
    CUDA_CHECK(cudaMalloc((void **)&fkern_gpu, sizeof(fcomplex) * fkern_size));

    for (stage = 0; stage < numharmstages; stage++)
    {
        harmtosum = (stage == 0 ? 2 : 1 << stage);
        for (harm = 1; harm < harmtosum; harm += 2)
        {

            offset_base = offset_array[stage][harm - 1];

            fftlen = subharminfs[stage][harm - 1].kern[0][0].fftlen;
            numkern = subharminfs[stage][harm - 1].numkern;

            for (int ii = 0; ii < numkern; ii++)
            {
                for (int jj = 0; jj < fftlen; jj++)
                {
                    offset_tmp = offset_base + fftlen * ii + jj;
                    fkern_cpu[offset_tmp].r = subharminfs[stage][harm - 1].kern[0][ii].data[jj].r;
                    fkern_cpu[offset_tmp].i = subharminfs[stage][harm - 1].kern[0][ii].data[jj].i;
                }
            }
        }
    }
    cudaMemcpy(fkern_gpu, fkern_cpu, sizeof(fcomplex) * fkern_size, cudaMemcpyHostToDevice);

    free(fkern_cpu);

    return fkern_gpu;
}

// batch create subharmonics
/* Only defer preparation on the existing fused-median path.  The caller
 * additionally excludes parameter tiling and the multi-DM batched path. */
int accel_grouped_prepare_enabled(const accelobs *obs, int max_fftlen)
{
    const char *env = getenv("ACCEL_GROUP_PREPARE");
    return !(env && strcmp(env, "0") == 0) &&
        (obs->mmap_file || obs->dat_input) && obs->fft != NULL && !obs->inmem &&
        (obs->numharmstages == 5 || obs->numharmstages == 6) &&
        obs->numw == 0 && obs->numz == 201 &&
        obs->nph <= 0.0f && obs->norm_type == 0 &&
        accel_fuse_spread_zero_enabled_cu() && ACCEL_NUMBETWEEN == 4 &&
        max_fftlen <= 4096;
}

/* P1: prepare every row in a harmonic stage together, then run one median/
 * spread and forward cuFFT batch per contiguous run of equal FFT lengths.
 * P2: for integral rlo and rstep within the exact FP32 integer range, moving
 * 32 frequency blocks preserves the subharmonic rounding phase at every
 * dyadic harmonic up to 32.  Keep the original map layout and reuse a prefix
 * for the final partial batch.  Other geometries use the same GPU formula
 * without caching.  All reads/writes are ordered on the search stream. */
void accel_prepare_grouped_stage(const AccelFftAccumulateTask *tasks_host,
    const AccelFftAccumulateTask *tasks_dev, int task_count, int stage,
    int batch_start_index, accelobs *obs, cudaStream_t stream)
{
    int batch_size = tasks_host[0].batch_size;
    size_t rows = (size_t)task_count * batch_size;
    double rstep = (double)obs->corr_uselen * ACCEL_DR;
    const char *env = getenv("ACCEL_CACHE_RINDS");
    int periodic = !(env && strcmp(env, "0") == 0) &&
        obs->rlo >= 0.0 && obs->rlo == floor(obs->rlo) &&
        rstep == floor(rstep) &&
        (double)obs->highestbin + rstep <= 16777216.0;
    int phase = batch_start_index % 32;
    unsigned int rebuild_mask = 0;

    ensure_workspace_device_buffer((void **)&g_subharm_workspace.lobin_dev,
        &g_subharm_workspace.lobin_dev_bytes, rows * sizeof(long long), stream);
    ensure_workspace_device_buffer((void **)&g_subharm_workspace.fullrlo_dev,
        &g_subharm_workspace.fullrlo_dev_bytes, rows * sizeof(double), stream);

    prepare_grouped_subharm_metadata_gpu(tasks_dev, task_count, stage, obs->rlo,
        batch_start_index, obs->corr_uselen, g_subharm_workspace.fullrlo_dev,
        g_subharm_workspace.lobin_dev, batch_size, stream);
    for (int t = 0; t < task_count; t++)
    {
        accel_rinds_cache_entry_t *key = &rinds_cache[tasks_host[t].harm_slot_index];
        if (periodic && key->rows >= batch_size && key->rlo == obs->rlo &&
            key->corr_uselen == obs->corr_uselen && key->stage == stage &&
            key->phase == phase)
            continue;
        rebuild_mask |= 1U << t;
        *key = (accel_rinds_cache_entry_t){
            obs->rlo, obs->corr_uselen, stage, phase, periodic ? batch_size : 0};
    }
    if (rebuild_mask)
        build_grouped_rinds_gpu(tasks_dev, task_count, stage,
            g_subharm_workspace.fullrlo_dev, g_subharm_workspace.lobin_dev,
            obs->corr_uselen, batch_size, rebuild_mask, stream);

    for (int first = 0; first < task_count; )
    {
        int fftlen = tasks_host[first].fftlen;
        int end = first + 1;
        while (end < task_count && tasks_host[end].fftlen == fftlen)
            end++;
        int group_rows = (end - first) * batch_size;
        fcomplex *pdata = tasks_host[first].pdata;
        prepare_median_spread_gpu(obs->fft_gpu, obs->lobin, obs->numbins,
            g_subharm_workspace.lobin_dev + (size_t)first * batch_size,
            fftlen / ACCEL_NUMBETWEEN, pdata, group_rows, stream);
        forward_fft_batch(fftlen, pdata, group_rows, stream);
        first = end;
    }
}

static void subharm_fderivs_vol_cu_batch_impl(
    ffdotpows_cu *ffdot_array,
    int numharm,
    int harmnum,
    double *fullrlo_array, // store batch fullrlo
    double *fullrhi_array, // store batch fullrhi
    subharminfo *shi,      // store batch subharminfo
    accelobs *obs,         // store batch accelobs
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_idx,
	int batch_start_index,
	fcomplex *pdata_override,
	AccelFftGroupTask *group_task,
	AccelFftAccumulateTask *accumulate_group_task,
	ffdotpows_cu *accumulate_fundamentals,
	int run_fft, int defer_prepare) // size of batch
{
    // local variables needed
    int numdata, fftlen, binoffset;
    long long lobin;
    double drlo, drhi, harm_fract;
    fcomplex *data;
    long long *lobin_array_host = NULL;
    long long *lobin_dev = NULL;
    double *fullrlo_dev = NULL;
    unsigned short *zinds_dev = NULL;

    // prepare device-side input buffers
    fcomplex *data_dev;
    fcomplex *pdata_dev;
    float *powers_dev = NULL;
    float *local_powers_dev = NULL;
    double *norms_dev = NULL;
    int can_extract_on_gpu;
	int powers_precomputed = 0;
	int padded_powers = accel_padded_powers_enabled_cu();
	int accumulate_to_fundamental = (accumulate_fundamentals != NULL);
	int powers_slot_idx = ((numharm == 1 && harmnum == 1) ? 0 : (inds_idx + 1))
	                          + g_powers_pipe_offset;

    (void)full_tmpout_array;

    accel_nvtx_push("subharm_fderivs_vol_cu_batch");
    if (powers_slot_idx < 0 || powers_slot_idx >= inds_array_count)
    {
        fprintf(stderr,
                "Invalid accelsearch GPU powers slot index %d (inds_idx=%d, slots=%d)\n",
                powers_slot_idx, inds_idx, inds_array_count);
        exit(EXIT_FAILURE);
    }
    fftlen = shi->kern[0][0].fftlen;
    binoffset = shi->kern[0][0].kern_half_width;
    numdata = fftlen / ACCEL_NUMBETWEEN;
    harm_fract = (double)harmnum / (double)numharm;
    can_extract_on_gpu = ((obs->mmap_file || obs->dat_input) && obs->fft != NULL);
    const int fuse_spread = accel_fuse_spread_zero_enabled_cu();
    const int fused_median = can_extract_on_gpu &&
        (obs->numharmstages == 5 || obs->numharmstages == 6) &&
        obs->numw == 0 && obs->numz == 201 && obs->nph <= 0.0f && obs->norm_type == 0 &&
        fuse_spread && ACCEL_NUMBETWEEN == 4 && numdata > 0 && numdata <= 1024 &&
        fftlen == 4 * numdata;
    if (!fused_median)
    {
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.data_dev,
                                       &g_subharm_workspace.data_bytes,
                                       (size_t)(sizeof(fcomplex) * numdata * batch_size),
                                       stream);
    }
    if (pdata_override == NULL)
    {
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.pdata_dev,
                                       &g_subharm_workspace.pdata_bytes,
                                       (size_t)(sizeof(fcomplex) * fftlen * batch_size),
                                       stream);
    }
    ensure_workspace_host_buffer((void **)&g_subharm_workspace.lobin_array_host,
                                 &g_subharm_workspace.lobin_host_bytes,
                                 (size_t)(sizeof(long long) * batch_size));
    data_dev = g_subharm_workspace.data_dev;
    pdata_dev = (pdata_override != NULL) ? pdata_override : g_subharm_workspace.pdata_dev;
    lobin_array_host = g_subharm_workspace.lobin_array_host;
    if (can_extract_on_gpu || (numharm > 1 && !obs->inmem))
    {
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.lobin_dev,
                                       &g_subharm_workspace.lobin_dev_bytes,
                                       (size_t)(sizeof(long long) * batch_size),
                                       stream);
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.fullrlo_dev,
                                       &g_subharm_workspace.fullrlo_dev_bytes,
                                       (size_t)(sizeof(double) * batch_size),
                                       stream);
        lobin_dev = g_subharm_workspace.lobin_dev;
        fullrlo_dev = g_subharm_workspace.fullrlo_dev;
    }
    if (can_extract_on_gpu)
    {
        ensure_accelobs_fft_on_gpu(obs, stream);
    }
    if (!(numharm == 1 && harmnum == 1))
    {
        ensure_inds_buffer(inds_idx,
                           (size_t)(obs->corr_uselen * sizeof(unsigned short) * batch_size),
                           stream);
    }
    if (!fused_median && obs->nph <= 0.0f)
    {
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.powers_dev,
                                       &g_subharm_workspace.powers_bytes,
                                       (size_t)(sizeof(float) * numdata * batch_size),
                                       stream);
        powers_dev = g_subharm_workspace.powers_dev;
        if (obs->norm_type == 0)
        {
            ensure_workspace_device_buffer((void **)&g_subharm_workspace.norms_dev,
                                           &g_subharm_workspace.norms_bytes,
                                           (size_t)(sizeof(double) * batch_size),
                                           stream);
            norms_dev = g_subharm_workspace.norms_dev;
        }
        else
        {
            ensure_workspace_device_buffer((void **)&g_subharm_workspace.local_powers_dev,
                                           &g_subharm_workspace.local_powers_bytes,
                                           (size_t)(sizeof(float) * numdata * batch_size),
                                           stream);
            local_powers_dev = g_subharm_workspace.local_powers_dev;
        }
    }
    ensure_workspace_host_buffer((void **)&g_subharm_workspace.idx_array_host,
                                 &g_subharm_workspace.idx_host_bytes,
                                 (size_t)(sizeof(int) * batch_size));
    // loop through each batch
    const int shared_zlo = shi->zlo;
    const int shared_wlo = shi->wlo;
    if (numharm > 1 && !obs->inmem)
        zinds_dev = get_zinds_device_cache(shi, shi->fundamental_zlo,
                                           shi->fundamental_numzs,
                                           harm_fract, shared_zlo, stream);
    for (int b = 0; b < batch_size; b++)
    {
        double fullrlo = fullrlo_array[b];
        double fullrhi = fullrhi_array[b];

        ffdotpows_cu *ffdot = &ffdot_array[b];
        /* Calculate and get the required amplitudes */
        drlo = calc_required_r(harm_fract, fullrlo);
        drhi = calc_required_r(harm_fract, fullrhi);
        ffdot->rlo = (long long)floor(drlo);
        ffdot->zlo = shared_zlo;
        ffdot->wlo = shared_wlo;

        // The +1 below is important!
        ffdot->numrs = (int)((ceil(drhi) - floor(drlo)) * ACCEL_RDR + DBLCORRECT) + 1;
        if (numharm == 1 && harmnum == 1)
        {
            ffdot->numrs = obs->corr_uselen;
        }
        else
        {
            if (ffdot->numrs % ACCEL_RDR)
                ffdot->numrs = (ffdot->numrs / ACCEL_RDR + 1) * ACCEL_RDR;
        }
        ffdot->numzs = shi->numkern_zdim;
        ffdot->numws = shi->numkern_wdim;
        if (numharm == 1 && harmnum == 1)
        {
            ffdot->rinds = shi->rinds;
            ffdot->zinds = shi->zinds;
        }
        else
        {
            deep_copy_ffdotpows_cpu2cu(ffdot, obs->corr_uselen,
                                       inds_array[inds_idx], zinds_dev, b);
        }
        /* Determine the largest kernel halfwidth needed to analyze the current subharmonic */
        /* Verified numerically that, as long as we have symmetric z's and w's, */
        /* shi->kern[0][0].kern_half_width is the maximal halfwidth over the range of w's and z's */
        lobin = ffdot->rlo - binoffset;
        lobin_array_host[b] = lobin;

        if (!can_extract_on_gpu)
        {
            data = get_fourier_amplitudes(lobin, numdata, obs);
            CUDA_CHECK(cudaMemcpyAsync(&data_dev[b * numdata], data,
                                       (size_t)(sizeof(fcomplex) * numdata),
                                       cudaMemcpyHostToDevice, stream));
            vect_free(data);
        }
    }
    if (!defer_prepare)
    {
        if (can_extract_on_gpu || (numharm > 1 && !obs->inmem))
        {
            prepare_subharm_batch_metadata_gpu(obs->rlo, batch_start_index,
                                               obs->corr_uselen, binoffset,
                                               harm_fract, fullrlo_dev, lobin_dev,
                                               batch_size, stream);
        }

        if (numharm > 1 && !obs->inmem)
        {
            rinds_cache[inds_idx].rows = 0;
            build_rinds_batch_gpu(fullrlo_dev, lobin_dev, obs->corr_uselen,
                                  binoffset, harm_fract, inds_array[inds_idx],
                                  batch_size, stream);
        }

        if (can_extract_on_gpu && !fused_median)
        {
            accel_nvtx_push("extract_fourier");
            if (obs->nph <= 0.0f && powers_dev != NULL)
            {
                extract_fourier_amplitudes_batch_power_gpu(
                    obs->fft_gpu, obs->lobin, obs->numbins, lobin_dev, numdata,
                    data_dev, powers_dev, batch_size, stream);
                powers_precomputed = 1;
            }
            else
            {
                extract_fourier_amplitudes_batch_gpu(obs->fft_gpu, obs->lobin, obs->numbins,
                                                     lobin_dev, numdata, data_dev,
                                                     batch_size, stream);
            }
            accel_nvtx_pop();
        }

        if (!fused_median)
        {
            accel_nvtx_push("normalize_fourier");
            normalize_fourier_amplitudes_batch_gpu(data_dev, numdata, batch_size, obs->nph, obs->norm_type,
                                                   powers_dev, local_powers_dev, norms_dev, stream,
                                                   powers_precomputed);
            accel_nvtx_pop();
        }

        {
            accel_nvtx_push("spread_forward_fft");
            if (fused_median)
            {
                prepare_median_spread_gpu(obs->fft_gpu, obs->lobin, obs->numbins, lobin_dev,
                                          numdata, pdata_dev, batch_size, stream);
            }
            else if (fuse_spread)
            {
                spread_no_pad_zero_batch_gpu(data_dev, numdata, pdata_dev, fftlen,
                                             ACCEL_NUMBETWEEN, batch_size, stream);
            }
            else
            {
                CUDA_CHECK(cudaMemsetAsync(pdata_dev, 0, (size_t)(sizeof(fcomplex) * fftlen * batch_size), stream));
                spread_no_pad_batch_gpu(data_dev, numdata, pdata_dev, fftlen, ACCEL_NUMBETWEEN, batch_size, stream);
            }
            forward_fft_batch(fftlen, pdata_dev, batch_size, stream);
            accel_nvtx_pop();
        }
    }

    /*
     * 64-bit Indexing Requirement:
     * powers_len and plane_stride represent element counts in the f-fdot plane.
     * When batch_size >= 128 (e.g. 128 * numws * numzs * max_rs_len), the product
     * can exceed 2^31 - 1 elements (> 8 GB memory). Using size_t / 64-bit arithmetic
     * prevents 32-bit signed integer overflow and CUDA illegal memory access.
     */
    size_t powers_len = 0;
    int max_rs_len = 0;
    size_t plane_stride = 0;
    for (int b = 0; b < batch_size; b++)
    {
        ffdotpows_cu *ffdot = &ffdot_array[b];
        if (ffdot->numrs > max_rs_len)
            max_rs_len = ffdot->numrs;
        if (!padded_powers)
            powers_len += (size_t)ffdot->numws * (size_t)ffdot->numzs * (size_t)ffdot->numrs;
    }
	if (padded_powers || accumulate_to_fundamental)
	{
		plane_stride = (size_t)ffdot_array[0].numws * (size_t)ffdot_array[0].numzs * (size_t)max_rs_len;
		if (padded_powers)
			powers_len = plane_stride * (size_t)batch_size;
		for (int b = 0; b < batch_size; b++)
			ffdot_array[b].numrs = max_rs_len;
	}

	float *powers_dev_batch;
	int *idx_array = g_subharm_workspace.idx_array_host;
	if (!accumulate_to_fundamental)
	{
		ensure_powers_slot_buffer(powers_slot_idx,
								  (size_t)(powers_len * sizeof(float)),
								  stream);
		powers_dev_batch = powers_slot_array[powers_slot_idx];
		int idx = 0;
		for (int b = 0; b < batch_size; b++)
		{
			ffdotpows_cu *ffdot = &ffdot_array[b];
			if (padded_powers)
			{
				ffdot->powers = &powers_dev_batch[b * plane_stride];
				idx_array[b] = b * plane_stride;
			}
			else
			{
				ffdot->powers = &powers_dev_batch[idx];
				idx_array[b] = idx;
				idx += ffdot->numws * ffdot->numzs * ffdot->numrs;
			}
		}
	}
	else
	{
		for (int b = 0; b < batch_size; b++)
			ffdot_array[b].powers = NULL;
	}

	if (run_fft)
	{
		if (accumulate_to_fundamental)
		{
			accel_nvtx_push("do_fft_batch_accumulate");
			do_fft_batch_accumulate_to_fundamental(
				fftlen, binoffset, ffdot_array, accumulate_fundamentals,
				pdata_dev, full_tmpdat_array, batch_size, fkern, inds_idx,
				stream);
			accel_nvtx_pop();
		}
		else
		{
			accel_nvtx_push("do_fft_batch");
			int used_callback = padded_powers && numharm == 1 && harmnum == 1 &&
			    try_fundamental_fft_callback(fftlen, binoffset, ffdot_array, pdata_dev, fkern,
			                                 full_tmpdat_array, batch_size, plane_stride, stream,
                                             obs->numharmstages, obs->numw == 0);
			if (!used_callback)
				do_fft_batch(fftlen, binoffset, ffdot_array, shi, pdata_dev, idx_array,
				             full_tmpdat_array, full_tmpdat_array, batch_size, fkern, stream,
				             padded_powers, plane_stride, max_rs_len);
			accel_nvtx_pop();
		}
	}
    else
    {
        if (pdata_override == NULL ||
            (group_task == NULL && accumulate_group_task == NULL) ||
            (group_task != NULL && !padded_powers))
        {
            fprintf(stderr,
                    "Invalid grouped FFT prepare request (task=%p accum_task=%p pdata=%p padded=%d)\n",
                    (void *)group_task, (void *)accumulate_group_task,
                    (void *)pdata_override, padded_powers);
            exit(EXIT_FAILURE);
        }
        if (group_task != NULL)
        {
            group_task->fftlen = fftlen;
            group_task->binoffset = binoffset;
            group_task->batch_size = batch_size;
            group_task->ws_len = ffdot_array[0].numws;
            group_task->zs_len = ffdot_array[0].numzs;
            group_task->plane_stride = plane_stride;
            group_task->max_rs_len = max_rs_len;
            group_task->fft_base = 0;
            group_task->output_base = 0;
            group_task->pdata = pdata_dev;
            group_task->fkern = fkern;
            group_task->powers = ffdot_array[0].powers;
        }
        if (accumulate_group_task != NULL)
        {
            accumulate_group_task->fftlen = fftlen;
            accumulate_group_task->binoffset = binoffset;
            accumulate_group_task->batch_size = batch_size;
            accumulate_group_task->ws_len = ffdot_array[0].numws;
            accumulate_group_task->zs_len = ffdot_array[0].numzs;
            accumulate_group_task->numrs = max_rs_len;
            accumulate_group_task->wlo = ffdot_array[0].wlo;
            accumulate_group_task->harm_slot_index = inds_idx;
            accumulate_group_task->fft_base = 0;
            accumulate_group_task->pdata = pdata_dev;
            accumulate_group_task->fkern = fkern;
            accumulate_group_task->rinds = ffdot_array[0].rinds;
            accumulate_group_task->zinds = ffdot_array[0].zinds;
        }
    }
    accel_nvtx_pop();
}

void subharm_fderivs_vol_cu_batch(
    ffdotpows_cu *ffdot_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_idx,
    int batch_start_index)
{
	subharm_fderivs_vol_cu_batch_impl(
		ffdot_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi, obs,
		stream, full_tmpdat_array, full_tmpout_array, batch_size, fkern,
		inds_idx, batch_start_index, NULL, NULL, NULL, NULL, 1, 0);
}

void subharm_fderivs_vol_cu_batch_prepare(
    ffdotpows_cu *ffdot_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_idx,
    int batch_start_index,
    fcomplex *pdata_override,
    AccelFftGroupTask *group_task)
{
	subharm_fderivs_vol_cu_batch_impl(
		ffdot_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi, obs,
		stream, full_tmpdat_array, full_tmpout_array, batch_size, fkern,
		inds_idx, batch_start_index, pdata_override, group_task, NULL, NULL, 0, 0);
}

void subharm_fderivs_vol_cu_batch_accumulate(
	ffdotpows_cu *subharmonic_array,
	ffdotpows_cu *fundamental_array,
	int numharm,
	int harmnum,
	double *fullrlo_array,
	double *fullrhi_array,
	subharminfo *shi,
	accelobs *obs,
	cudaStream_t stream,
	fcomplex *full_tmpdat_array,
	fcomplex *full_tmpout_array,
	int batch_size,
	fcomplex *fkern,
	int inds_idx,
	int batch_start_index)
{
	accel_nvtx_push("subharm_fderivs_vol_cu_batch_accumulate");
	subharm_fderivs_vol_cu_batch_impl(
		subharmonic_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
		obs, stream, full_tmpdat_array, full_tmpout_array, batch_size, fkern,
		inds_idx, batch_start_index, NULL, NULL, NULL, fundamental_array, 1, 0);
	accel_nvtx_pop();
}

void subharm_fderivs_vol_cu_batch_accumulate_prepare(
	ffdotpows_cu *subharmonic_array,
	ffdotpows_cu *fundamental_array,
	int numharm,
	int harmnum,
	double *fullrlo_array,
	double *fullrhi_array,
	subharminfo *shi,
	accelobs *obs,
	cudaStream_t stream,
	fcomplex *full_tmpdat_array,
	fcomplex *full_tmpout_array,
	int batch_size,
	fcomplex *fkern,
	int inds_idx,
	int batch_start_index,
	fcomplex *pdata_override,
	AccelFftAccumulateTask *group_task)
{
	accel_nvtx_push("subharm_fderivs_vol_cu_batch_accumulate_prepare");
	subharm_fderivs_vol_cu_batch_impl(
		subharmonic_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
		obs, stream, full_tmpdat_array, full_tmpout_array, batch_size, fkern,
		inds_idx, batch_start_index, pdata_override, NULL, group_task,
		fundamental_array, 0, 0);
	accel_nvtx_pop();
}

void subharm_fderivs_vol_cu_batch_accumulate_prepare_ex(
	ffdotpows_cu *subharmonic_array,
	ffdotpows_cu *fundamental_array,
	int numharm,
	int harmnum,
	double *fullrlo_array,
	double *fullrhi_array,
	subharminfo *shi,
	accelobs *obs,
	cudaStream_t stream,
	fcomplex *full_tmpdat_array,
	fcomplex *full_tmpout_array,
	int batch_size,
	fcomplex *fkern,
	int inds_idx,
	int batch_start_index,
	fcomplex *pdata_override,
	AccelFftAccumulateTask *group_task, int defer_prepare)
{
	accel_nvtx_push("subharm_fderivs_vol_cu_batch_accumulate_prepare");
	subharm_fderivs_vol_cu_batch_impl(
		subharmonic_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
		obs, stream, full_tmpdat_array, full_tmpout_array, batch_size, fkern,
		inds_idx, batch_start_index, pdata_override, NULL, group_task,
		fundamental_array, 0, defer_prepare);
	accel_nvtx_pop();
}

static accelcand *create_accelcand(float power, float sigma,
                                   int numharm, double r, double z, double w)
{
    accelcand *obj;

    obj = (accelcand *)malloc(sizeof(accelcand));
    obj->power = power;
    obj->sigma = sigma;
    obj->numharm = numharm;
    obj->r = r;
    obj->z = z;
    obj->w = w;
    obj->pows = NULL;
    obj->hirs = NULL;
    obj->hizs = NULL;
    obj->hiws = NULL;
    obj->derivs = NULL;
    obj->pooled_arrays = 0;
    return obj;
}

static GSList *insert_new_accelcand_last(GSList *list, float power, float sigma,
                                         int numharm, double rr, double zz, double ww, int *added, GSList **tmp_list_ptr, GSList **prev_list_ptr)
/* Checks the current list to see if there is already */
/* a candidate within ACCEL_CLOSEST_R bins.  If not,  */
/* it adds it to the list in increasing freq order.   */
/* Record last insert position, search new cand from  */
/* head or last position.                             */
{
    GSList *new_list;
    double prev_diff_r = ACCEL_CLOSEST_R + 1.0, next_diff_r;

    *added = 0;
    if (!list)
    {
        *tmp_list_ptr = g_slist_alloc();
        (*tmp_list_ptr)->data =
            (gpointer *)create_accelcand(power, sigma, numharm, rr, zz, ww);
        *added = 1;
        return *tmp_list_ptr;
    }

    /* Initialize tmp_list and prev_list with the values from the pointers */
    GSList *tmp_list = *tmp_list_ptr;
    GSList *prev_list = *prev_list_ptr;

    /* Find the correct position in the list for the candidate */

    while ((tmp_list->next) && (((accelcand *)(tmp_list->data))->r < rr))
    {
        prev_list = tmp_list;
        tmp_list = tmp_list->next;
    }
    next_diff_r = fabs(rr - ((accelcand *)(tmp_list->data))->r);
    if (prev_list)
    {
        prev_diff_r = fabs(rr - ((accelcand *)(prev_list->data))->r);
    }

    /* Similar candidate(s) is(are) present */

    if (prev_diff_r < ACCEL_CLOSEST_R)
    {
        /* Overwrite the prev cand */
        if (((accelcand *)(prev_list->data))->sigma < sigma)
        {
            free_accelcand(prev_list->data, NULL);
            prev_list->data = (gpointer *)create_accelcand(power, sigma,
                                                           numharm, rr, zz, ww);
            *added = 1;
        }
        if (next_diff_r < ACCEL_CLOSEST_R)
        {
            if (((accelcand *)(tmp_list->data))->sigma < sigma)
            {
                free_accelcand(tmp_list->data, NULL);
                if (*added)
                {
                    /* Remove the next cand */
                    list = g_slist_remove_link(list, tmp_list);
                    g_slist_free_1(tmp_list);
                    tmp_list = prev_list->next;
                    if (!tmp_list)
                    {
                        tmp_list = list;
                        prev_list = NULL;
                    }
                }
                else
                {
                    /* Overwrite the next cand */
                    tmp_list->data = (gpointer *)create_accelcand(power, sigma,
                                                                  numharm, rr, zz, ww);
                    *added = 1;
                }
            }
        }
    }
    else if (next_diff_r < ACCEL_CLOSEST_R)
    {
        /* Overwrite the next cand */
        if (((accelcand *)(tmp_list->data))->sigma < sigma)
        {
            free_accelcand(tmp_list->data, NULL);
            tmp_list->data = (gpointer *)create_accelcand(power, sigma,
                                                          numharm, rr, zz, ww);
            *added = 1;
        }
    }
    else
    { /* This is a new candidate */
        new_list = g_slist_alloc();
        new_list->data =
            (gpointer *)create_accelcand(power, sigma, numharm, rr, zz, ww);
        *added = 1;
        if (!tmp_list->next &&
            (((accelcand *)(tmp_list->data))->r < (rr - ACCEL_CLOSEST_R)))
        {
            tmp_list->next = new_list;
            *tmp_list_ptr = tmp_list;
            *prev_list_ptr = prev_list;
            return list;
        }
        if (prev_list)
        {
            prev_list->next = new_list;
            new_list->next = tmp_list;
            *tmp_list_ptr = new_list;
            *prev_list_ptr = prev_list;
            return list;
        }
        else
        {
            new_list->next = list;
            *tmp_list_ptr = list;
            *prev_list_ptr = new_list;
            return new_list;
        }
    }
    *tmp_list_ptr = tmp_list;
    *prev_list_ptr = prev_list;
    return list;
}

GSList *insert_searchvalue_chunk_to_cands(
    int fundamental_numrs,
    int fundamental_numzs,
    int fundamental_numws,
    long long *fundamental_rlos,
    int fundamental_zlo,
    int fundamental_wlo,
    int proper_batch_size,
    size_t fundamental_rlos_count,
    double *numindeps,
    GSList *cands,
    SearchValue *search_results,
    unsigned long long int search_num,
    long long single_batch_size,
    int numharmstages)
{
    int ii, jj, kk;

    long long fundamental_size = (long long)fundamental_numrs *
                                 (long long)fundamental_numzs *
                                 (long long)fundamental_numws;
    long long stage_span;
    long long rz_span;
    (void)numindeps;

    if (search_num <= 0)
        return cands;
    if (fundamental_numrs <= 0 || fundamental_numzs <= 0 ||
        fundamental_numws <= 0 || proper_batch_size <= 0 ||
        numharmstages <= 0 || single_batch_size <= 0 ||
        fundamental_size <= 0 || fundamental_rlos == NULL ||
        fundamental_rlos_count == 0)
    {
        fprintf(stderr,
                "Invalid SearchValue decode dimensions: numrs=%d numzs=%d numws=%d proper_batch_size=%d numharmstages=%d single_batch_size=%lld fundamental_size=%lld rlos_count=%zu\n",
                fundamental_numrs, fundamental_numzs, fundamental_numws,
                proper_batch_size, numharmstages, single_batch_size,
                fundamental_size, fundamental_rlos_count);
        exit(EXIT_FAILURE);
    }
    stage_span = (long long)numharmstages * fundamental_size;
    rz_span = (long long)fundamental_numzs * (long long)fundamental_numrs;
    if (stage_span <= 0)
    {
        fprintf(stderr,
                "Invalid SearchValue decode stage span: numharmstages=%d fundamental_size=%lld stage_span=%lld\n",
                numharmstages, fundamental_size, stage_span);
        exit(EXIT_FAILURE);
    }

    // record last insert position
    GSList *tmp_list = cands;
    GSList *prev_list = NULL;
    double last_rr = 0;

    for (int hitnum = 0; hitnum < (int)search_num; hitnum++)
    {
        long long raw_index = search_results[hitnum].index;
        long long current_batch;
        long long in_batch_id;
        long long b;
        long long act_id;
        int stage;
        int nh;
        long long fund_id;
        long long index;

        if (raw_index < 0)
        {
            fprintf(stderr,
                    "Invalid SearchValue index: hit=%d search_num=%llu index=%lld\n",
                    hitnum, search_num, raw_index);
            exit(EXIT_FAILURE);
        }
        current_batch = raw_index / single_batch_size;
        in_batch_id = raw_index % single_batch_size;
        b = in_batch_id / stage_span;
        act_id = in_batch_id % stage_span;
        stage = (int)(act_id / fundamental_size);
        fund_id = current_batch * (long long)proper_batch_size + b;
        index = act_id % fundamental_size;
        ii = (int)(index / rz_span);
        jj = (int)((index / fundamental_numrs) % fundamental_numzs);
        kk = (int)(index % fundamental_numrs);

        if (b < 0 || b >= proper_batch_size ||
            stage < 0 || stage >= numharmstages ||
            stage >= (int)(8 * sizeof(int) - 1) ||
            fund_id < 0 || (size_t)fund_id >= fundamental_rlos_count ||
            ii < 0 || ii >= fundamental_numws ||
            jj < 0 || jj >= fundamental_numzs ||
            kk < 0 || kk >= fundamental_numrs)
        {
            fprintf(stderr,
                    "Invalid SearchValue decode: hit=%d search_num=%llu index=%lld current_batch=%lld in_batch_id=%lld b=%lld stage=%d fund_id=%lld ii=%d jj=%d kk=%d numrs=%d numzs=%d numws=%d proper_batch_size=%d numharmstages=%d single_batch_size=%lld fundamental_size=%lld stage_span=%lld rlos_count=%zu\n",
                    hitnum, search_num, raw_index, current_batch,
                    in_batch_id, b, stage, fund_id, ii, jj, kk,
                    fundamental_numrs, fundamental_numzs, fundamental_numws,
                    proper_batch_size, numharmstages, single_batch_size,
                    fundamental_size, stage_span, fundamental_rlos_count);
            exit(EXIT_FAILURE);
        }
        nh = 1 << stage;

        float pow, sig;
        double rr, zz, ww;
        int added = 0;

        pow = search_results[hitnum].pow;
        sig = search_results[hitnum].sig;
        rr = (fundamental_rlos[fund_id] + kk * (double)ACCEL_DR) / (double)nh;
        zz = (fundamental_zlo + jj * (double)ACCEL_DZ) / (double)nh;
        ww = (fundamental_wlo + ii * (double)ACCEL_DW) / (double)nh;

        /*If the current rr >= the previous rr, continue searching from the last position;
        otherwise, start searching again from the beginning of cands list.*/
        if (rr <= last_rr || tmp_list == prev_list)
        {
            tmp_list = cands;
            prev_list = NULL;
        }

        {
            cands = insert_new_accelcand_last(cands, pow, sig, nh,
                                              rr, zz, ww, &added, &tmp_list, &prev_list);
        }
        last_rr = rr;
    }

    return cands;
}
static void subharm_fderivs_vol_cu_batch_many_impl(
    ffdotpows_cu *ffdot_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs_list,
    int file_count,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_idx,
    int batch_start_index,
    ffdotpows_cu *accumulate_fundamentals,
    int harm_slot_index,
    fcomplex *pdata_override,
    AccelFftGroupTask *group_task,
    AccelFftAccumulateTask *accumulate_group_task,
    int run_fft)
{
    int fftlen, binoffset, numdata;
    double harm_fract;
    int total_batch;
    accelobs *obs0;
    fcomplex *data_dev;
    fcomplex *pdata_dev;
    float *powers_dev = NULL;
    float *local_powers_dev = NULL;
    double *norms_dev = NULL;
    unsigned short *zinds_dev = NULL;
    int powers_precomputed = 0;
    int padded_powers = accel_padded_powers_enabled_cu();
    int shared_zlo;
    int shared_wlo;
    int accumulate_to_fundamental = (accumulate_fundamentals != NULL);
    int powers_slot_idx = (numharm == 1 && harmnum == 1) ? 0 : (inds_idx + 1);
    /* 64-bit element indexing across multi-file / large batch dimensions */
    size_t powers_len = 0;
    int max_rs_len = 0;
    size_t plane_stride = 0;

    (void)full_tmpout_array;

    if (file_count <= 0 || batch_size <= 0)
        return;

    obs0 = &obs_list[0];
    total_batch = file_count * batch_size;
    fftlen = shi->kern[0][0].fftlen;
    binoffset = shi->kern[0][0].kern_half_width;
    numdata = fftlen / ACCEL_NUMBETWEEN;
    harm_fract = (double)harmnum / (double)numharm;

    if (numharm > 1 && (inds_idx < 0 || inds_idx >= inds_array_count))
    {
        fprintf(stderr,
                "Invalid accelsearch GPU rinds slot index %d (slots=%d)\n",
                inds_idx, inds_array_count);
        exit(EXIT_FAILURE);
    }
    if (!accumulate_to_fundamental &&
        (powers_slot_idx < 0 || powers_slot_idx >= inds_array_count))
    {
        fprintf(stderr,
                "Invalid accelsearch GPU powers slot index %d (inds_idx=%d, slots=%d)\n",
                powers_slot_idx, inds_idx, inds_array_count);
        exit(EXIT_FAILURE);
    }
    if (accumulate_to_fundamental && harm_slot_index < 0)
    {
        fprintf(stderr,
                "Invalid accelsearch GPU harmonic slot index %d\n",
                harm_slot_index);
        exit(EXIT_FAILURE);
    }

    ensure_workspace_device_buffer((void **)&g_subharm_workspace.data_dev,
                                   &g_subharm_workspace.data_bytes,
                                   (size_t)sizeof(fcomplex) * (size_t)numdata *
                                       (size_t)total_batch,
                                   stream);
    if (pdata_override == NULL)
    {
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.pdata_dev,
                                       &g_subharm_workspace.pdata_bytes,
                                       (size_t)sizeof(fcomplex) * (size_t)fftlen *
                                           (size_t)total_batch,
                                       stream);
    }
    ensure_workspace_host_buffer((void **)&g_subharm_workspace.lobin_array_host,
                                 &g_subharm_workspace.lobin_host_bytes,
                                 (size_t)sizeof(long long) *
                                     (size_t)total_batch);
    ensure_workspace_host_buffer((void **)&g_subharm_workspace.fullrlo_array_host,
                                 &g_subharm_workspace.fullrlo_host_bytes,
                                 (size_t)sizeof(double) *
                                     (size_t)total_batch);
    ensure_workspace_device_buffer((void **)&g_subharm_workspace.lobin_dev,
                                   &g_subharm_workspace.lobin_dev_bytes,
                                   (size_t)sizeof(long long) *
                                       (size_t)total_batch,
                                   stream);
    ensure_workspace_device_buffer((void **)&g_subharm_workspace.fullrlo_dev,
                                   &g_subharm_workspace.fullrlo_dev_bytes,
                                   (size_t)sizeof(double) *
                                       (size_t)total_batch,
                                   stream);
    ensure_workspace_host_buffer((void **)&g_subharm_workspace.idx_array_host,
                                 &g_subharm_workspace.idx_host_bytes,
                                 (size_t)sizeof(int) * (size_t)total_batch);
    data_dev = g_subharm_workspace.data_dev;
    pdata_dev = (pdata_override != NULL) ? pdata_override : g_subharm_workspace.pdata_dev;

    if (!(numharm == 1 && harmnum == 1))
    {
        ensure_inds_buffer(inds_idx,
                           (size_t)obs0->corr_uselen *
                               (size_t)sizeof(unsigned short) *
                               (size_t)total_batch,
                           stream);
    }

    if (obs0->nph <= 0.0f)
    {
        ensure_workspace_device_buffer((void **)&g_subharm_workspace.powers_dev,
                                       &g_subharm_workspace.powers_bytes,
                                       (size_t)sizeof(float) *
                                           (size_t)numdata *
                                           (size_t)total_batch,
                                       stream);
        powers_dev = g_subharm_workspace.powers_dev;
        if (obs0->norm_type == 0)
        {
            ensure_workspace_device_buffer((void **)&g_subharm_workspace.norms_dev,
                                           &g_subharm_workspace.norms_bytes,
                                           (size_t)sizeof(double) *
                                               (size_t)total_batch,
                                           stream);
            norms_dev = g_subharm_workspace.norms_dev;
        }
        else
        {
            ensure_workspace_device_buffer((void **)&g_subharm_workspace.local_powers_dev,
                                           &g_subharm_workspace.local_powers_bytes,
                                           (size_t)sizeof(float) *
                                               (size_t)numdata *
                                               (size_t)total_batch,
                                           stream);
            local_powers_dev = g_subharm_workspace.local_powers_dev;
        }
    }

    shared_zlo = shi->zlo;
    shared_wlo = shi->wlo;
    if (numharm > 1 && !obs0->inmem)
        zinds_dev = get_zinds_device_cache(shi, shi->fundamental_zlo,
                                           shi->fundamental_numzs,
                                           harm_fract, shared_zlo, stream);

    for (int file_idx = 0; file_idx < file_count; file_idx++)
    {
        for (int local_idx = 0; local_idx < batch_size; local_idx++)
        {
            int b = file_idx * batch_size + local_idx;
            double fullrlo = fullrlo_array[local_idx];
            double fullrhi = fullrhi_array[local_idx];
            double drlo = calc_required_r(harm_fract, fullrlo);
            double drhi = calc_required_r(harm_fract, fullrhi);
            long long lobin;
            ffdotpows_cu *ffdot = &ffdot_array[b];

            ffdot->rlo = (long long)floor(drlo);
            ffdot->zlo = shared_zlo;
            ffdot->wlo = shared_wlo;
            ffdot->numrs = (int)((ceil(drhi) - floor(drlo)) *
                                      ACCEL_RDR +
                                  DBLCORRECT) +
                           1;
            if (numharm == 1 && harmnum == 1)
            {
                ffdot->numrs = obs0->corr_uselen;
                ffdot->rinds = shi->rinds;
                ffdot->zinds = shi->zinds;
            }
            else
            {
                if (ffdot->numrs % ACCEL_RDR)
                    ffdot->numrs =
                        (ffdot->numrs / ACCEL_RDR + 1) * ACCEL_RDR;
                deep_copy_ffdotpows_cpu2cu(ffdot, obs0->corr_uselen,
                                           inds_array[inds_idx], zinds_dev, b);
            }
            ffdot->numzs = shi->numkern_zdim;
            ffdot->numws = shi->numkern_wdim;
            lobin = ffdot->rlo - binoffset;
            g_subharm_workspace.lobin_array_host[b] = lobin;
            g_subharm_workspace.fullrlo_array_host[b] = fullrlo;
        }
    }

    prepare_subharm_batch_metadata_many_gpu(
        obs0->rlo, batch_start_index, obs0->corr_uselen, binoffset,
        harm_fract, g_subharm_workspace.fullrlo_dev,
        g_subharm_workspace.lobin_dev, total_batch, batch_size, stream);

    if (numharm > 1 && !obs0->inmem)
    {
        rinds_cache[inds_idx].rows = 0;
        build_rinds_batch_gpu(g_subharm_workspace.fullrlo_dev,
                              g_subharm_workspace.lobin_dev,
                              obs0->corr_uselen, binoffset, harm_fract,
                              inds_array[inds_idx], total_batch, stream);
    }

    if (obs0->nph <= 0.0f && powers_dev != NULL)
    {
        extract_fourier_amplitudes_batch_many_power_gpu(
            (const fcomplex *const *)g_subharm_workspace.fft_ptrs_dev,
            obs0->lobin, obs0->numbins, g_subharm_workspace.lobin_dev,
            numdata, data_dev, powers_dev, total_batch, batch_size, stream);
        powers_precomputed = 1;
    }
    else
    {
        extract_fourier_amplitudes_batch_many_gpu(
            (const fcomplex *const *)g_subharm_workspace.fft_ptrs_dev,
            obs0->lobin, obs0->numbins, g_subharm_workspace.lobin_dev,
            numdata, data_dev, total_batch, batch_size, stream);
    }

    normalize_fourier_amplitudes_batch_gpu(data_dev, numdata, total_batch,
                                           obs0->nph, obs0->norm_type,
                                           powers_dev, local_powers_dev,
                                           norms_dev, stream,
                                           powers_precomputed);
    CUDA_CHECK(cudaMemsetAsync(pdata_dev, 0,
                               (size_t)sizeof(fcomplex) *
                                   (size_t)fftlen *
                                   (size_t)total_batch,
                               stream));
    spread_no_pad_batch_gpu(data_dev, numdata, pdata_dev, fftlen,
                            ACCEL_NUMBETWEEN, total_batch, stream);
    forward_fft_batch(fftlen, pdata_dev, total_batch, stream);

    for (int b = 0; b < total_batch; b++)
    {
        ffdotpows_cu *ffdot = &ffdot_array[b];
        if (ffdot->numrs > max_rs_len)
            max_rs_len = ffdot->numrs;
        if (!padded_powers)
            powers_len += (size_t)ffdot->numws * (size_t)ffdot->numzs * (size_t)ffdot->numrs;
    }
    if (padded_powers || accumulate_to_fundamental)
    {
        plane_stride = (size_t)ffdot_array[0].numws * (size_t)ffdot_array[0].numzs *
                       (size_t)max_rs_len;
        if (!accumulate_to_fundamental)
            powers_len = plane_stride * (size_t)total_batch;
        for (int b = 0; b < total_batch; b++)
            ffdot_array[b].numrs = max_rs_len;
    }

    if (!accumulate_to_fundamental)
    {
        ensure_powers_slot_buffer(powers_slot_idx,
                                  (size_t)powers_len * sizeof(float), stream);
        float *powers_dev_batch = powers_slot_array[powers_slot_idx];
        int idx = 0;
        int *idx_array = g_subharm_workspace.idx_array_host;

        for (int b = 0; b < total_batch; b++)
        {
            ffdotpows_cu *ffdot = &ffdot_array[b];
            if (padded_powers)
            {
                ffdot->powers = &powers_dev_batch[b * plane_stride];
                idx_array[b] = b * plane_stride;
            }
            else
            {
                ffdot->powers = &powers_dev_batch[idx];
                idx_array[b] = idx;
                idx += ffdot->numws * ffdot->numzs * ffdot->numrs;
            }
        }
    }
    else
    {
        for (int b = 0; b < total_batch; b++)
            ffdot_array[b].powers = NULL;
    }

    if (run_fft)
    {
        if (accumulate_to_fundamental)
        {
            do_fft_batch_accumulate_to_fundamental(
                fftlen, binoffset, ffdot_array, accumulate_fundamentals,
                pdata_dev, full_tmpdat_array, total_batch, fkern,
                harm_slot_index, stream);
        }
        else
        {
            do_fft_batch(fftlen, binoffset, ffdot_array, shi, pdata_dev,
                         g_subharm_workspace.idx_array_host, full_tmpdat_array,
                         full_tmpdat_array, total_batch, fkern, stream,
                         padded_powers, plane_stride, max_rs_len);
        }
    }
    else
    {
        if (pdata_override == NULL ||
            (group_task == NULL && accumulate_group_task == NULL) ||
            (group_task != NULL && !padded_powers))
        {
            fprintf(stderr,
                    "Invalid grouped many FFT prepare request (task=%p accum_task=%p pdata=%p padded=%d)\n",
                    (void *)group_task, (void *)accumulate_group_task,
                    (void *)pdata_override, padded_powers);
            exit(EXIT_FAILURE);
        }
        if (group_task != NULL)
        {
            group_task->fftlen = fftlen;
            group_task->binoffset = binoffset;
            group_task->batch_size = total_batch;
            group_task->ws_len = ffdot_array[0].numws;
            group_task->zs_len = ffdot_array[0].numzs;
            group_task->plane_stride = plane_stride;
            group_task->max_rs_len = max_rs_len;
            group_task->fft_base = 0;
            group_task->output_base = 0;
            group_task->pdata = pdata_dev;
            group_task->fkern = fkern;
            group_task->powers = ffdot_array[0].powers;
        }
        if (accumulate_group_task != NULL)
        {
            accumulate_group_task->fftlen = fftlen;
            accumulate_group_task->binoffset = binoffset;
            accumulate_group_task->batch_size = total_batch;
            accumulate_group_task->ws_len = ffdot_array[0].numws;
            accumulate_group_task->zs_len = ffdot_array[0].numzs;
            accumulate_group_task->numrs = max_rs_len;
            accumulate_group_task->wlo = ffdot_array[0].wlo;
            accumulate_group_task->harm_slot_index = harm_slot_index;
            accumulate_group_task->fft_base = 0;
            accumulate_group_task->pdata = pdata_dev;
            accumulate_group_task->fkern = fkern;
            accumulate_group_task->rinds = ffdot_array[0].rinds;
            accumulate_group_task->zinds = ffdot_array[0].zinds;
        }
    }
}

void subharm_fderivs_vol_cu_batch_many(
    ffdotpows_cu *ffdot_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs_list,
    int file_count,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_idx,
    int batch_start_index)
{
    subharm_fderivs_vol_cu_batch_many_impl(
        ffdot_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
        obs_list, file_count, stream, full_tmpdat_array, full_tmpout_array,
        batch_size, fkern, inds_idx, batch_start_index, NULL, inds_idx,
        NULL, NULL, NULL, 1);
}

void subharm_fderivs_vol_cu_batch_many_accumulate(
    ffdotpows_cu *subharmonic_array,
    ffdotpows_cu *fundamental_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs_list,
    int file_count,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_buffer_idx,
    int harm_slot_index,
    int batch_start_index)
{
    subharm_fderivs_vol_cu_batch_many_impl(
        subharmonic_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
        obs_list, file_count, stream, full_tmpdat_array, full_tmpout_array,
        batch_size, fkern, inds_buffer_idx, batch_start_index,
        fundamental_array, harm_slot_index, NULL, NULL, NULL, 1);
}

void subharm_fderivs_vol_cu_batch_many_accumulate_prepare(
    ffdotpows_cu *subharmonic_array,
    ffdotpows_cu *fundamental_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs_list,
    int file_count,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_buffer_idx,
    int harm_slot_index,
    int batch_start_index,
    fcomplex *pdata_override,
    AccelFftAccumulateTask *group_task)
{
    subharm_fderivs_vol_cu_batch_many_impl(
        subharmonic_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
        obs_list, file_count, stream, full_tmpdat_array, full_tmpout_array,
        batch_size, fkern, inds_buffer_idx, batch_start_index,
        fundamental_array, harm_slot_index, pdata_override, NULL, group_task, 0);
}

void subharm_fderivs_vol_cu_batch_many_prepare(
    ffdotpows_cu *ffdot_array,
    int numharm,
    int harmnum,
    double *fullrlo_array,
    double *fullrhi_array,
    subharminfo *shi,
    accelobs *obs_list,
    int file_count,
    cudaStream_t stream,
    fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array,
    int batch_size,
    fcomplex *fkern,
    int inds_idx,
    int batch_start_index,
    fcomplex *pdata_override,
    AccelFftGroupTask *group_task)
{
    subharm_fderivs_vol_cu_batch_many_impl(
        ffdot_array, numharm, harmnum, fullrlo_array, fullrhi_array, shi,
        obs_list, file_count, stream, full_tmpdat_array, full_tmpout_array,
        batch_size, fkern, inds_idx, batch_start_index, NULL, inds_idx,
        pdata_override, group_task, NULL, 0);
}

GSList *insert_to_cands(
    int fundamental_numrs,
    int fundamental_numzs,
    int fundamental_numws,
    long long *fundamental_rlos,
    int fundamental_zlo,
    int fundamental_wlo,
    int proper_batch_size,
    double *numindeps,
    GSList *cands,
    SearchValue *search_results,
    unsigned long long int search_num,
    long long single_batch_size,
    int numharmstages,
    cudaStream_t main_stream,
    cudaStream_t sub_stream)
{
    (void)main_stream;
    (void)sub_stream;
    cands = insert_searchvalue_chunk_to_cands(
        fundamental_numrs, fundamental_numzs, fundamental_numws,
        fundamental_rlos, fundamental_zlo, fundamental_wlo,
        proper_batch_size, (size_t)proper_batch_size, numindeps, cands,
        search_results, search_num, single_batch_size, numharmstages);
    free(search_results);

    return cands;
}
