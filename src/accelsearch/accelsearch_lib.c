/*
 * PISCES acceleration search: Fourier-domain search driver and CUDA task scheduling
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
#include "accel_fft_bounds.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <assert.h>
#include <sys/time.h>
#include <time.h>
/*#undef USEMMAP*/

#ifdef USEMMAP
#include <unistd.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#endif

#include "cuda_runtime.h"
#include "cuda_helper.h"
#include "accel_nvtx.h"

// Use OpenMP
#ifdef _OPENMP
#include <omp.h>
extern void set_openmp_numthreads(int numthreads);
#endif

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

#define NEAREST_INT(x) (int)(x < 0 ? x - 0.5 : x + 0.5)

#ifndef ACCEL_STAGE_ACCUMULATOR
#define ACCEL_STAGE_ACCUMULATOR 1
#endif

#ifndef ACCEL_STAGE_GROUPED_CUFFT
#define ACCEL_STAGE_GROUPED_CUFFT 0
#endif

#define ACCEL_TIMING_MAX_STAGES 6
#define ACCEL_STAGE_GROUPED_MAX_TASKS 64
#define ACCEL_SUBW_DEVICE_CAPACITY_LIB 12832
#ifndef ACCEL_GROUPED_PRE_ZT
#define ACCEL_GROUPED_PRE_ZT 4
#endif

#ifndef ACCEL_GROUPED_PRE_BT
#define ACCEL_GROUPED_PRE_BT 2
#endif

void free_ffdotpows_cu_batch(ffdotpows_cu *ffd_array, int batch_size,
                             cudaStream_t sub_stream);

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

void free_subharmonic_cu_batch(SubharmonicMap *ffd_array, int batch_size,
                               int num_expand, cudaStream_t sub_stream);

subharminfo **create_subharminfos_cu(accelobs *obs);
subharminfo **create_subharminfos_cu_wtile(accelobs *obs,
                                           int fundamental_wlo,
                                           int fundamental_numws);
subharminfo **create_subharminfos_cu_tile(accelobs *obs,
                                          int fundamental_zlo,
                                          int fundamental_numzs,
                                          int fundamental_wlo,
                                          int fundamental_numws);
void free_subharminfos_cu(accelobs *obs, subharminfo **shis);

static int compare_searchvalue_index_asc(const void *a, const void *b)
{
    const SearchValue *va = (const SearchValue *)a;
    const SearchValue *vb = (const SearchValue *)b;

    if (va->index < vb->index)
        return -1;
    if (va->index > vb->index)
        return 1;
    return 0;
}

void fuse_add_search_batch(ffdotpows_cu *fundamentals,
                           SubharmonicMap *subhmap,
                           int stages,
                           int fundamental_num,
                           cudaStream_t stream,
                           SearchValue *search_results,
                           unsigned long long int *search_nums,
                           long long pre_size,
                           int proper_batch_size,
                           int max_searchnum,
                           int *too_large,
                           int kk_start,
                           int kk_count);
void fuse_add_search_batch_many(ffdotpows_cu *fundamentals,
                                SubharmonicMap *subhmap, int stages,
                                int batch_per_file, int file_count,
                                cudaStream_t stream,
                                SearchValue *search_results,
                                unsigned long long int *search_nums,
                                long long pre_size, int proper_batch_size,
                                int max_searchnum, int *too_large,
                                int kk_start, int kk_count);
void search_accumulated_stage_many(ffdotpows_cu *fundamentals, int stage,
                                   int numharmstages, int batch_per_file,
                                   int file_count, cudaStream_t stream,
                                   SearchValue *search_results,
                                   unsigned long long int *search_nums,
                                   long long pre_size, int proper_batch_size,
                                   int max_searchnum, int *too_large,
                                   int kk_start, int kk_count);
void set_accel_hit_window(const unsigned long long *counter, long long first, long long end);
void search_accumulated_stage(ffdotpows_cu *fundamentals,
                              int stage,
                              int numharmstages,
                              int fundamental_num,
                              cudaStream_t stream,
                              SearchValue *search_results,
                              unsigned long long int *search_nums,
                              long long pre_size,
                              int proper_batch_size,
                              int max_searchnum,
                              int *too_large,
                              int kk_start,
                              int kk_count);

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
    int numharmstages);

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
    cudaStream_t sub_stream);

void sort_search_results(SearchValue *search_results, unsigned long long int search_num);
void clear_cache();
void finalize_search_sigmas(SearchValue *search_results,
                            unsigned long long int search_num,
                            long long fundamental_size,
                            long long single_batch_size,
                            int numharmstages,
                            cudaStream_t stream);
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
	    int batch_start_index);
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
    int batch_start_index);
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
    AccelFftAccumulateTask *group_task);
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
    AccelFftAccumulateTask *group_task, int defer_prepare);
int accel_grouped_prepare_enabled(const accelobs *obs, int max_fftlen);
void accel_prepare_grouped_stage(const AccelFftAccumulateTask *tasks_host,
    const AccelFftAccumulateTask *tasks_dev, int task_count, int stage,
    int batch_start_index, accelobs *obs, cudaStream_t stream);
void do_fft_grouped_accumulate_pass(
    AccelFftAccumulateTask *tasks_dev,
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
    int *too_large, int first_stage, int pre_bt,
    const AccelFftAccumulateTask *tasks_host, int rind_phase);
void do_fft_grouped_accumulate_stage_many(
    AccelFftAccumulateTask *tasks_dev, int task_count,
    AccelFftPreTile *tiles_dev, int group_count, const int *group_fftlen,
    const long long *group_tmp_base_elems, const long long *group_total_ffts,
    const int *group_tile_start, const int *group_tile_count,
    int total_batch, int batch_per_file, int file_count,
    ffdotpows_cu *fundamental_array, fcomplex *tmp_array,
    cudaStream_t stream, cudaEvent_t pre_done_event,
    cudaEvent_t cufft_done_event, cudaEvent_t after_done_event,
    int stage, int numharmstages, SearchValue *search_results,
    unsigned long long int *search_nums, long long pre_size,
    int max_searchnum, int *too_large);
void subharm_fderivs_vol_cu_batch_many(
    ffdotpows_cu *ffdot_array, int numharm, int harmnum,
    double *fullrlo_array, double *fullrhi_array, subharminfo *shi,
    accelobs *obs_list, int file_count, cudaStream_t stream,
    fcomplex *full_tmpdat_array, fcomplex *full_tmpout_array,
    int batch_size, fcomplex *fkern, int inds_idx,
    int batch_start_index);
void prepare_accelobs_fft_many_on_gpu(accelobs *obs_list, int file_count,
                                      cudaStream_t stream);
void subharm_fderivs_vol_cu_batch_many_accumulate_prepare(
    ffdotpows_cu *subharmonic_array, ffdotpows_cu *fundamental_array,
    int numharm, int harmnum, double *fullrlo_array, double *fullrhi_array,
    subharminfo *shi, accelobs *obs_list, int file_count,
    cudaStream_t stream, fcomplex *full_tmpdat_array,
    fcomplex *full_tmpout_array, int batch_size, fcomplex *fkern,
    int inds_buffer_idx, int harm_slot_index, int batch_start_index,
    fcomplex *pdata_override, AccelFftAccumulateTask *group_task);
void pack_subharmonic_maps_from_desc(ffdotpows_cu *desc,
                                     SubharmonicMap *out,
                                     int batch_size,
                                     int harm_index,
                                     cudaStream_t stream);
void pack_subharmonic_maps_from_desc(ffdotpows_cu *desc,
                                     SubharmonicMap *out,
                                     int batch_size,
                                     int harm_index,
                                     cudaStream_t stream);

void init_inds_array(int size);
void free_inds_array(void);
void set_powers_pipe_offset(int offset);
int get_powers_pipe_offset(void);
void ensure_accelobs_fft_cache_on_gpu(accelobs *obs, cudaStream_t stream);

fcomplex *fkern_host_to_dev(subharminfo **subharminfs, int numharmstages, int **offset_array);
void init_constant_device(int *subw_host, int subw_size, float *powcuts_host, int *numharms_host, double *numindeps_host, int numharmstages_size);

extern float calc_median_powers(fcomplex *amplitudes, int numamps);
extern void zapbirds(double lobin, double hibin, long numbins,
                     FILE *fftfile, fcomplex *fft, int constamp);

long long timeInMilliseconds(void);

static inline int readenv_atoi(char *env)
{
    char *p;
    if ((p = getenv(env)))
        return (atoi(p));
    else
        return (0);
}

typedef struct
{
    int valid;
    int numharmstages;
    int corr_uselen;
    int fftlen;
    int zhi;
    int whi;
    int inmem;
    int single_loop;
    int fundamental_numzs;
    int fundamental_numws;
} accel_gpu_runtime_key_t;

typedef struct
{
    accel_gpu_runtime_key_t key;
    cudaStream_t main_stream;
    cudaStream_t sub_stream;
    cudaStream_t drain_stream;
    fcomplex *fkern_gpu;
    int **offset_array;
    fcomplex *full_tmpdat_array;
    size_t full_tmpdat_bytes;
    fcomplex *grouped_pdata_array;
    size_t grouped_pdata_bytes;
    AccelFftAccumulateTask *grouped_tasks_dev;
    size_t grouped_tasks_dev_bytes;
    AccelFftPreTile *grouped_tiles_dev;
    size_t grouped_tiles_dev_bytes;
    SubharmonicMap *subharmonics_add;
    size_t subharmonics_add_bytes;
    ffdotpows_cu *subharmonics_desc_dev;
    size_t subharmonics_desc_dev_bytes;
    SubharmonicMap *subharmonics_add_host;
    size_t subharmonics_add_host_bytes;
    ffdotpows_cu *fundamentals_host;
    size_t fundamentals_host_bytes;
    ffdotpows_cu *subharmonics_desc_host;
    size_t subharmonics_desc_host_bytes;
    SearchValue *search_results_base;
    size_t search_results_bytes;
    int *d_too_large;
    unsigned long long int *search_nums;
    int *too_large_host;
    unsigned long long int *search_nums_host;
    SearchValue *chunk_host;
    size_t chunk_host_bytes;
} accel_gpu_runtime_t;

static accel_gpu_runtime_t g_accel_gpu_runtime = {0};

typedef struct
{
    int in_use;
    int batch_start;
    int current_batch;
    int current_batch_size;
    SearchValue *d_results;
    size_t d_results_bytes;
    unsigned long long int *d_count;
    int *d_too_large;
    unsigned long long int *h_count;
    int *h_too_large;
    SearchValue *h_results;
    size_t h_results_bytes;
    ffdotpows_cu *h_subharmonics_desc;
    size_t h_subharmonics_desc_bytes;
    AccelFftAccumulateTask *h_grouped_tasks;
    size_t h_grouped_tasks_bytes;
    AccelFftPreTile *h_grouped_tiles;
    size_t h_grouped_tiles_bytes;
    cudaEvent_t gpu_done_event;
    cudaEvent_t ready_event;
    int timing_enabled;
    int timing_stage_count;
    cudaEvent_t timing_batch_start;
    cudaEvent_t timing_fundamental_done;
    cudaEvent_t timing_stage_accum_start[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_accum_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_search_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_group_prepare_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_group_task_h2d_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_group_pre_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_group_cufft_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_stage_group_after_done[ACCEL_TIMING_MAX_STAGES];
    cudaEvent_t timing_ready_event;
    int timing_grouped_cufft;
} AccelSearchResultSlot;

static AccelSearchResultSlot *g_result_slots = NULL;
static int g_result_slot_count = 0;
static void free_result_slots(AccelSearchResultSlot *slots, int num_slots);

#if ACCEL_STAGE_GROUPED_CUFFT
/* Geometry only: data pointers, rinds, zinds, and normalization stay per task. */
typedef struct
{
    int task_count;
    int batch_size;
    int pre_bt;
    int fftlen[ACCEL_STAGE_GROUPED_MAX_TASKS];
    int numws[ACCEL_STAGE_GROUPED_MAX_TASKS];
    int numzs[ACCEL_STAGE_GROUPED_MAX_TASKS];
    long long fft_base[ACCEL_STAGE_GROUPED_MAX_TASKS];
    int group_count;
    int group_fftlen[ACCEL_STAGE_GROUPED_MAX_TASKS];
    int group_tile_start[ACCEL_STAGE_GROUPED_MAX_TASKS];
    int group_tile_count[ACCEL_STAGE_GROUPED_MAX_TASKS];
    long long group_total_ffts[ACCEL_STAGE_GROUPED_MAX_TASKS];
    long long group_tmp_base_elems[ACCEL_STAGE_GROUPED_MAX_TASKS];
    AccelFftPreTile *tiles_host;
    AccelFftPreTile *tiles_dev;
} AccelGroupedLayout;

/* Separate full/tail entries avoid invalidating a full batch at every DM end. */
static AccelGroupedLayout g_grouped_layouts[ACCEL_TIMING_MAX_STAGES][2];
static unsigned long long g_grouped_layout_builds;
static unsigned long long g_grouped_layout_reuses;

static void free_grouped_layouts(void)
{
    for (int stage = 0; stage < ACCEL_TIMING_MAX_STAGES; stage++)
        for (int tail = 0; tail < 2; tail++)
        {
            AccelGroupedLayout *layout = &g_grouped_layouts[stage][tail];
            if (layout->tiles_dev)
                CUDA_CHECK(cudaFree(layout->tiles_dev));
            if (layout->tiles_host)
                CUDA_CHECK(cudaFreeHost(layout->tiles_host));
            memset(layout, 0, sizeof(*layout));
        }
}

static AccelGroupedLayout *prepare_grouped_layout(
    int stage, int tail, AccelFftAccumulateTask *tasks, int task_count,
    size_t tmp_bytes, cudaStream_t stream, int pre_bt)
{
    if (stage < 0 || stage >= ACCEL_TIMING_MAX_STAGES || task_count <= 0 ||
        task_count > ACCEL_STAGE_GROUPED_MAX_TASKS)
    {
        fprintf(stderr, "Invalid grouped cuFFT layout dimensions\n");
        exit(EXIT_FAILURE);
    }
    AccelGroupedLayout *layout = &g_grouped_layouts[stage][tail];
    int matches = layout->task_count == task_count &&
                  layout->batch_size == tasks[0].batch_size && layout->pre_bt == pre_bt;
    for (int ti = 0; ti < task_count && matches; ti++)
        matches = layout->fftlen[ti] == tasks[ti].fftlen &&
                  layout->numws[ti] == tasks[ti].ws_len &&
                  layout->numzs[ti] == tasks[ti].zs_len;
    if (matches)
    {
        for (int ti = 0; ti < task_count; ti++)
            tasks[ti].fft_base = layout->fft_base[ti];
        g_grouped_layout_reuses++;
        return layout;
    }

    /* A shape change may follow queued work using the previous table. */
    if (layout->tiles_dev)
    {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaFree(layout->tiles_dev));
        CUDA_CHECK(cudaFreeHost(layout->tiles_host));
    }
    memset(layout, 0, sizeof(*layout));
    layout->task_count = task_count;
    layout->batch_size = tasks[0].batch_size;
    layout->pre_bt = pre_bt;
    int task_group[ACCEL_STAGE_GROUPED_MAX_TASKS];
    size_t tile_count = 0;
    for (int ti = 0; ti < task_count; ti++)
    {
        const AccelFftAccumulateTask *task = &tasks[ti];
        layout->fftlen[ti] = task->fftlen;
        layout->numws[ti] = task->ws_len;
        layout->numzs[ti] = task->zs_len;
        int gi;
        for (gi = 0; gi < layout->group_count; gi++)
            if (layout->group_fftlen[gi] == task->fftlen)
                break;
        if (gi == layout->group_count)
            layout->group_fftlen[layout->group_count++] = task->fftlen;
        task_group[ti] = gi;
        layout->fft_base[ti] = layout->group_total_ffts[gi] * task->fftlen;
        layout->group_total_ffts[gi] +=
            (long long)task->batch_size * task->ws_len * task->zs_len;
        tile_count += (size_t)task->ws_len *
            ((task->zs_len + ACCEL_GROUPED_PRE_ZT - 1) / ACCEL_GROUPED_PRE_ZT) *
            ((task->batch_size + pre_bt - 1) / pre_bt);
    }
    long long tmp_elems = 0;
    for (int gi = 0; gi < layout->group_count; gi++)
    {
        layout->group_tmp_base_elems[gi] = tmp_elems;
        for (int ti = 0; ti < task_count; ti++)
            if (task_group[ti] == gi)
                layout->fft_base[ti] += tmp_elems;
        tmp_elems += layout->group_total_ffts[gi] * layout->group_fftlen[gi];
    }
    if ((size_t)tmp_elems > tmp_bytes / sizeof(fcomplex) || tile_count > INT_MAX)
    {
        fprintf(stderr, "Grouped cuFFT layout exceeds buffer capacity\n");
        exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaHostAlloc((void **)&layout->tiles_host,
                             tile_count * sizeof(AccelFftPreTile),
                             cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc((void **)&layout->tiles_dev,
                          tile_count * sizeof(AccelFftPreTile)));
    int tile = 0;
    for (int gi = 0; gi < layout->group_count; gi++)
    {
        layout->group_tile_start[gi] = tile;
        for (int ti = 0; ti < task_count; ti++)
        {
            if (task_group[ti] != gi)
                continue;
            const AccelFftAccumulateTask *task = &tasks[ti];
            int ztiles = (task->zs_len + ACCEL_GROUPED_PRE_ZT - 1) /
                         ACCEL_GROUPED_PRE_ZT;
            for (int ww = 0; ww < task->ws_len; ww++)
                for (int ztile = 0; ztile < ztiles; ztile++)
                    for (int bb = 0; bb < task->batch_size; bb += pre_bt)
                        layout->tiles_host[tile++] =
                            (AccelFftPreTile){ti, bb, ww, ztile};
        }
        layout->group_tile_count[gi] = tile - layout->group_tile_start[gi];
    }
    CUDA_CHECK(cudaMemcpyAsync(layout->tiles_dev, layout->tiles_host,
                               tile_count * sizeof(AccelFftPreTile),
                               cudaMemcpyHostToDevice, stream));
    for (int ti = 0; ti < task_count; ti++)
        tasks[ti].fft_base = layout->fft_base[ti];
    g_grouped_layout_builds++;
    return layout;
}
#endif

typedef struct
{
    int fundamental_numrs;
    int fundamental_numzs;
    int fundamental_numws;
    int fundamental_zlo;
    int fundamental_wlo;
    int proper_batch_size;
    int numharmstages;
    int max_searchnum;
    long long fundamental_size;
    long long single_batch_size;
    long long *fundamental_rlos;
    size_t fundamental_rlos_count;
    double *numindeps_host;
    cudaStream_t copy_stream;
    long long *chunk_result_bytes;
} AccelSearchDrainCtx;

typedef struct
{
    int in_use;
    int batch_start;
    int current_batch;
    int current_batch_size;
    SearchValue *d_results;
    size_t d_results_bytes;
    SearchValue *h_results;
    size_t h_results_bytes;
    unsigned long long int *d_counts;
    unsigned long long int *h_counts;
    size_t counts_bytes;
    int *d_too_large;
    int *h_too_large;
    size_t too_large_bytes;
    AccelFftAccumulateTask *h_grouped_tasks;
    size_t h_grouped_tasks_bytes;
    AccelFftPreTile *h_grouped_tiles;
    size_t h_grouped_tiles_bytes;
    long long *h_fundamental_rlos;
    size_t h_fundamental_rlos_count;
    cudaEvent_t ready_event;
} AccelSearchManyResultSlot;

typedef struct
{
    int fundamental_numrs;
    int fundamental_numzs;
    int fundamental_numws;
    int fundamental_zlo;
    int fundamental_wlo;
    int proper_batch_size;
    int numharmstages;
    int max_searchnum;
    int file_count;
    long long fundamental_size;
    long long single_batch_size;
    double *numindeps_host;
    cudaStream_t copy_stream;
    GSList **cands_per_file;
    int *too_large_per_file;
    long long *chunk_result_bytes;
} AccelSearchManyDrainCtx;

static AccelSearchManyResultSlot *g_many_result_slots = NULL;
static int g_many_result_slot_count = 0;
static void free_many_result_slots(AccelSearchManyResultSlot *slots,
                                   int num_slots);

static int accel_env_int_lib(const char *name, int default_value, int min_value,
                             int max_value)
{
    const char *env = getenv(name);
    char *endptr = NULL;
    long value;

    if (env == NULL || env[0] == '\0')
        return default_value;
    value = strtol(env, &endptr, 10);
    if (endptr == env)
        return default_value;
    if (value < min_value)
        value = min_value;
    if (value > max_value)
        value = max_value;
    return (int)value;
}

static double accel_env_double_lib(const char *name, double default_value,
                                   double min_value, double max_value)
{
    const char *env = getenv(name);
    char *endptr = NULL;
    double value;

    if (env == NULL || env[0] == '\0')
        return default_value;
    value = strtod(env, &endptr);
    if (endptr == env)
        return default_value;
    if (value < min_value)
        value = min_value;
    if (value > max_value)
        value = max_value;
    return value;
}

static int accel_batch_timing_enabled_lib(void)
{
    static int initialized = 0;
    static int enabled = 0;

    if (!initialized)
    {
        enabled = accel_env_int_lib("ACCEL_BATCH_TIMING", 0, 0, 1);
        initialized = 1;
    }
    return enabled;
}

static int accel_calc_required_w_lib(double harm_fract, double wfull)
{
    return NEAREST_INT(ACCEL_RDW * wfull * harm_fract) * ACCEL_DW;
}

static int accel_w_tile_width_lib(int fundamental_numws, int single_loop)
{
    int max_tile;
    int default_tile;

    if (fundamental_numws <= 1)
        return fundamental_numws;
    max_tile = ACCEL_SUBW_DEVICE_CAPACITY_LIB / single_loop;
    if (max_tile < 1)
        max_tile = 1;
    default_tile = (fundamental_numws >= 4 ? 4 : fundamental_numws);
    if (default_tile > max_tile)
        default_tile = max_tile;
    return accel_env_int_lib("ACCEL_W_TILE", default_tile, 1,
                             MIN(fundamental_numws, max_tile));
}

static int accel_z_tile_width_lib(int fundamental_numzs)
{
    if (fundamental_numzs <= 1)
        return fundamental_numzs;
    return accel_env_int_lib("ACCEL_Z_TILE", 201, 1, fundamental_numzs);
}

static long long accel_cap_search_results_size_lib(long long requested_bytes,
                                                   int default_mib)
{
    int cap_mib = accel_env_int_lib("ACCEL_SEARCH_RESULTS_MIB",
                                    default_mib, 0, 65536);
    long long cap_bytes;

    if (cap_mib <= 0 || requested_bytes <= 0)
        return requested_bytes;
    cap_bytes = (long long)cap_mib * 1024LL * 1024LL;
    if (requested_bytes <= cap_bytes)
        return requested_bytes;
    cap_bytes -= cap_bytes % (long long)sizeof(SearchValue);
    if (cap_bytes < (long long)sizeof(SearchValue))
        cap_bytes = (long long)sizeof(SearchValue);
    return cap_bytes;
}

static void fill_subw_host_for_w_tile(int *subw_host, int numharmstages,
                                      int tile_numws, int tile_wlo)
{
    int id = 0;

    for (int ss = 0; ss < numharmstages; ss++)
    {
        int hs = ss > 0 ? (1 << ss) : 1;
        for (int hh = 1; hh < hs; hh += 2)
        {
            double harm_fract = (double)hh / (double)hs;
            for (int ii = 0; ii < tile_numws; ii++)
            {
                int ww = tile_wlo + ii * ACCEL_DW;
                subw_host[id * tile_numws + ii] =
                    accel_calc_required_w_lib(harm_fract, ww);
            }
            id++;
        }
    }
}

static void accel_batch_timing_header_once(void)
{
    static int printed = 0;

    if (printed)
        return;
    fprintf(stderr,
            "ACCEL_BATCH_TIMING,batch_start,current_batch,batch_size,"
            "ready_before_wait,slot_wait_ms,gpu_total_ms,"
            "fundamental_ms,stage0_search_ms,subharm_accum_ms,"
            "stage_search_ms,count_copy_ms,drain_cpu_ms,"
            "search_num,too_large,"
            "stage1_accum_ms,stage2_accum_ms,stage3_accum_ms,"
            "stage4_accum_ms,stage5_accum_ms,"
            "stage1_search_ms,stage2_search_ms,stage3_search_ms,"
            "stage4_search_ms,stage5_search_ms,"
            "stage1_group_prepare_ms,stage2_group_prepare_ms,"
            "stage3_group_prepare_ms,stage4_group_prepare_ms,"
            "stage5_group_prepare_ms,"
            "stage1_group_task_h2d_ms,stage2_group_task_h2d_ms,"
            "stage3_group_task_h2d_ms,stage4_group_task_h2d_ms,"
            "stage5_group_task_h2d_ms,"
            "stage1_group_pre_ms,stage2_group_pre_ms,"
            "stage3_group_pre_ms,stage4_group_pre_ms,"
            "stage5_group_pre_ms,"
            "stage1_group_cufft_ms,stage2_group_cufft_ms,"
            "stage3_group_cufft_ms,stage4_group_cufft_ms,"
            "stage5_group_cufft_ms,"
            "stage1_group_after_ms,stage2_group_after_ms,"
            "stage3_group_after_ms,stage4_group_after_ms,"
            "stage5_group_after_ms,finalize_copy_sync_ms,sort_ms,insert_ms\n");
    printed = 1;
}

static float accel_elapsed_event_ms(cudaEvent_t start_event,
                                    cudaEvent_t stop_event)
{
    float elapsed_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
    return elapsed_ms;
}

static double monotonic_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

typedef struct {
    double finalize_copy_sync_ms, sort_ms, insert_ms;
} AccelDrainTiming;

static void accel_print_batch_timing(const AccelSearchResultSlot *slot,
                                     const AccelSearchDrainCtx *ctx,
                                     unsigned long long int search_num,
                                     int ready_before_wait,
                                     long long wait_ms,
                                     long long drain_cpu_ms, AccelDrainTiming drain)
{
    float gpu_total_ms;
    float fundamental_ms;
    float stage0_search_ms = 0.0f;
    float subharm_accum_ms = 0.0f;
    float stage_search_ms = 0.0f;
    float stage_accum_ms[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float stage_search_ms_arr[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float group_prepare_ms[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float group_task_h2d_ms[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float group_pre_ms[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float group_cufft_ms[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float group_after_ms[ACCEL_TIMING_MAX_STAGES] = {0.0f};
    float count_copy_ms = 0.0f;
    int stage_count;

    if (!slot->timing_enabled)
        return;
    accel_batch_timing_header_once();

    stage_count = slot->timing_stage_count;
    if (stage_count > ctx->numharmstages)
        stage_count = ctx->numharmstages;
    if (stage_count > ACCEL_TIMING_MAX_STAGES)
        stage_count = ACCEL_TIMING_MAX_STAGES;

    gpu_total_ms = accel_elapsed_event_ms(slot->timing_batch_start,
                                          slot->timing_ready_event);
    fundamental_ms = accel_elapsed_event_ms(slot->timing_batch_start,
                                            slot->timing_fundamental_done);
    if (stage_count > 0)
        stage0_search_ms = accel_elapsed_event_ms(
            slot->timing_fundamental_done,
            slot->timing_stage_search_done[0]);
    for (int stage = 1; stage < stage_count; stage++)
    {
        stage_accum_ms[stage] = accel_elapsed_event_ms(
            slot->timing_stage_accum_start[stage],
            slot->timing_stage_accum_done[stage]);
        subharm_accum_ms += stage_accum_ms[stage];
        stage_search_ms_arr[stage] = accel_elapsed_event_ms(
            slot->timing_stage_accum_done[stage],
            slot->timing_stage_search_done[stage]);
        stage_search_ms += stage_search_ms_arr[stage];
        if (slot->timing_grouped_cufft)
        {
            group_prepare_ms[stage] = accel_elapsed_event_ms(
                slot->timing_stage_accum_start[stage],
                slot->timing_stage_group_prepare_done[stage]);
            group_task_h2d_ms[stage] = accel_elapsed_event_ms(
                slot->timing_stage_group_prepare_done[stage],
                slot->timing_stage_group_task_h2d_done[stage]);
            group_pre_ms[stage] = accel_elapsed_event_ms(
                slot->timing_stage_group_task_h2d_done[stage],
                slot->timing_stage_group_pre_done[stage]);
            group_cufft_ms[stage] = accel_elapsed_event_ms(
                slot->timing_stage_group_pre_done[stage],
                slot->timing_stage_group_cufft_done[stage]);
            group_after_ms[stage] = accel_elapsed_event_ms(
                slot->timing_stage_group_cufft_done[stage],
                slot->timing_stage_group_after_done[stage]);
        }
    }
    if (stage_count > 0)
        count_copy_ms = accel_elapsed_event_ms(
            slot->timing_stage_search_done[stage_count - 1],
            slot->timing_ready_event);

    fprintf(stderr,
            "ACCEL_BATCH_TIMING,%d,%d,%d,%d,%lld,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%lld,%llu,%d,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,"
            "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
            slot->batch_start, slot->current_batch, slot->current_batch_size,
            ready_before_wait, wait_ms, gpu_total_ms, fundamental_ms,
            stage0_search_ms, subharm_accum_ms, stage_search_ms,
            count_copy_ms, drain_cpu_ms, (unsigned long long)search_num,
            slot->h_too_large[0],
            stage_accum_ms[1], stage_accum_ms[2], stage_accum_ms[3],
            stage_accum_ms[4], stage_accum_ms[5],
            stage_search_ms_arr[1], stage_search_ms_arr[2],
            stage_search_ms_arr[3], stage_search_ms_arr[4],
            stage_search_ms_arr[5],
            group_prepare_ms[1], group_prepare_ms[2], group_prepare_ms[3],
            group_prepare_ms[4], group_prepare_ms[5],
            group_task_h2d_ms[1], group_task_h2d_ms[2],
            group_task_h2d_ms[3], group_task_h2d_ms[4],
            group_task_h2d_ms[5],
            group_pre_ms[1], group_pre_ms[2], group_pre_ms[3],
            group_pre_ms[4], group_pre_ms[5],
            group_cufft_ms[1], group_cufft_ms[2], group_cufft_ms[3],
            group_cufft_ms[4], group_cufft_ms[5],
            group_after_ms[1], group_after_ms[2], group_after_ms[3],
            group_after_ms[4], group_after_ms[5],
            drain.finalize_copy_sync_ms, drain.sort_ms, drain.insert_ms);
    fflush(stderr);
}

static int choose_auto_batch_size_lib(int requested_batch_size, int batch_size_max,
                                      int fft_len_max, int ws_len_max,
                                      int zs_len_max, int single_loop)
{
    int enabled = accel_env_int_lib("ACCEL_AUTO_BATCH", 0, 0, 1);
    int max_batch = accel_env_int_lib("ACCEL_AUTO_BATCH_MAX", 128, 1, 4096);
    double mem_frac = accel_env_double_lib("ACCEL_AUTO_BATCH_MEM_FRAC", 0.70,
                                           0.05, 0.95);
    size_t free_mem = 0, total_mem = 0;
    int best;
    int limit;

    if (!enabled)
        return requested_batch_size;
    best = requested_batch_size;
    limit = MIN(batch_size_max, max_batch);
    if (limit <= best)
        return best;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess || free_mem == 0)
        return best;

    for (int candidate = best + 1; candidate <= limit; candidate++)
    {
        double per_batch_bytes =
            (double)sizeof(fcomplex) * (double)fft_len_max *
                (double)ws_len_max * (double)zs_len_max +
            (double)single_loop * (double)sizeof(SubharmonicMap) +
            (double)(single_loop + 1) * (double)sizeof(ffdotpows_cu);
        double estimate = per_batch_bytes * (double)candidate;
        if (estimate > (double)free_mem * mem_frac)
            break;
        best = candidate;
    }

    if (best != requested_batch_size)
        fprintf(stderr,
                "[accel_auto_batch] effective batchsize %d (requested %d, max %d, mem_frac %.2f)\n",
                best, requested_batch_size, batch_size_max, mem_frac);
    return best;
}

static void init_result_slots(AccelSearchResultSlot **slots_out, int *num_slots_out,
                              size_t device_results_bytes,
                              size_t host_results_bytes,
                              size_t host_desc_bytes,
                              size_t grouped_tasks_bytes,
                              size_t grouped_tiles_bytes,
                              int persistent_runtime)
{
    int num_slots = accel_env_int_lib("ACCEL_RESULT_SLOTS", 3, 3, 16);
    int timing_enabled = accel_batch_timing_enabled_lib();
    if (persistent_runtime && g_result_slots != NULL)
    {
        const AccelSearchResultSlot *slot = &g_result_slots[0];
        int capacity_sufficient = g_result_slot_count == num_slots &&
            slot->d_results_bytes >= device_results_bytes &&
            slot->h_results_bytes >= host_results_bytes &&
            slot->h_subharmonics_desc_bytes >= host_desc_bytes &&
            slot->h_grouped_tasks_bytes >= grouped_tasks_bytes &&
            slot->h_grouped_tiles_bytes >= grouped_tiles_bytes &&
            (!timing_enabled || slot->timing_batch_start != NULL);
        if (capacity_sufficient)
        {
            *slots_out = g_result_slots;
            *num_slots_out = g_result_slot_count;
            if (timing_enabled)
                fprintf(stderr, "[accel_result_slots] reuse slots=%d device_mib=%.2f host_mib=%.2f\n",
                        num_slots, device_results_bytes / 1048576.0,
                        host_results_bytes / 1048576.0);
            return;
        }
        CUDA_CHECK(cudaStreamSynchronize(g_accel_gpu_runtime.main_stream));
        CUDA_CHECK(cudaStreamSynchronize(g_accel_gpu_runtime.sub_stream));
        CUDA_CHECK(cudaStreamSynchronize(g_accel_gpu_runtime.drain_stream));
        free_result_slots(g_result_slots, g_result_slot_count);
        g_result_slots = NULL;
        g_result_slot_count = 0;
    }
    AccelSearchResultSlot *slots =
        (AccelSearchResultSlot *)calloc((size_t)num_slots, sizeof(*slots));

    if (slots == NULL)
    {
        fprintf(stderr, "Failed to allocate accelsearch result slots\n");
        exit(EXIT_FAILURE);
    }

    for (int ii = 0; ii < num_slots; ii++)
    {
        slots[ii].d_results_bytes = device_results_bytes;
        slots[ii].h_results_bytes = host_results_bytes;
        slots[ii].h_subharmonics_desc_bytes = host_desc_bytes;
        slots[ii].h_grouped_tasks_bytes = grouped_tasks_bytes;
        slots[ii].h_grouped_tiles_bytes = grouped_tiles_bytes;
        CUDA_CHECK(cudaMalloc((void **)&slots[ii].d_results,
                              device_results_bytes));
        CUDA_CHECK(cudaMalloc((void **)&slots[ii].d_count,
                              sizeof(unsigned long long int)));
        CUDA_CHECK(cudaMalloc((void **)&slots[ii].d_too_large, sizeof(int)));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_count,
                                 sizeof(unsigned long long int),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_too_large, sizeof(int),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_results,
                                 host_results_bytes,
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_subharmonics_desc,
                                 host_desc_bytes,
                                 cudaHostAllocDefault));
        if (grouped_tasks_bytes > 0)
            CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_grouped_tasks,
                                     grouped_tasks_bytes,
                                     cudaHostAllocDefault));
        if (grouped_tiles_bytes > 0)
            CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_grouped_tiles,
                                     grouped_tiles_bytes,
                                     cudaHostAllocDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&slots[ii].gpu_done_event,
                                            cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&slots[ii].ready_event,
                                            cudaEventDisableTiming));
        if (!timing_enabled)
            continue;
        CUDA_CHECK(cudaEventCreate(&slots[ii].timing_batch_start));
        CUDA_CHECK(cudaEventCreate(&slots[ii].timing_fundamental_done));
        for (int stage = 0; stage < ACCEL_TIMING_MAX_STAGES; stage++)
        {
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_accum_start[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_accum_done[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_search_done[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_group_prepare_done[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_group_task_h2d_done[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_group_pre_done[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_group_cufft_done[stage]));
            CUDA_CHECK(cudaEventCreate(&slots[ii].timing_stage_group_after_done[stage]));
        }
        CUDA_CHECK(cudaEventCreate(&slots[ii].timing_ready_event));
    }

    *slots_out = slots;
    *num_slots_out = num_slots;
    if (persistent_runtime)
    {
        g_result_slots = slots;
        g_result_slot_count = num_slots;
    }
    if (timing_enabled)
        fprintf(stderr, "[accel_result_slots] build slots=%d device_mib=%.2f host_mib=%.2f\n",
                num_slots, device_results_bytes / 1048576.0,
                host_results_bytes / 1048576.0);
}

static void free_result_slots(AccelSearchResultSlot *slots, int num_slots)
{
    if (slots == NULL)
        return;
    for (int ii = 0; ii < num_slots; ii++)
    {
        if (slots[ii].gpu_done_event)
            CUDA_CHECK(cudaEventDestroy(slots[ii].gpu_done_event));
        if (slots[ii].ready_event)
            CUDA_CHECK(cudaEventDestroy(slots[ii].ready_event));
        if (slots[ii].timing_batch_start)
            CUDA_CHECK(cudaEventDestroy(slots[ii].timing_batch_start));
        if (slots[ii].timing_fundamental_done)
            CUDA_CHECK(cudaEventDestroy(slots[ii].timing_fundamental_done));
        for (int stage = 0; stage < ACCEL_TIMING_MAX_STAGES; stage++)
        {
            if (slots[ii].timing_stage_accum_start[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_accum_start[stage]));
            if (slots[ii].timing_stage_accum_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_accum_done[stage]));
            if (slots[ii].timing_stage_search_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_search_done[stage]));
            if (slots[ii].timing_stage_group_prepare_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_group_prepare_done[stage]));
            if (slots[ii].timing_stage_group_task_h2d_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_group_task_h2d_done[stage]));
            if (slots[ii].timing_stage_group_pre_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_group_pre_done[stage]));
            if (slots[ii].timing_stage_group_cufft_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_group_cufft_done[stage]));
            if (slots[ii].timing_stage_group_after_done[stage])
                CUDA_CHECK(cudaEventDestroy(slots[ii].timing_stage_group_after_done[stage]));
        }
        if (slots[ii].timing_ready_event)
            CUDA_CHECK(cudaEventDestroy(slots[ii].timing_ready_event));
        if (slots[ii].d_results)
            CUDA_CHECK(cudaFree(slots[ii].d_results));
        if (slots[ii].d_count)
            CUDA_CHECK(cudaFree(slots[ii].d_count));
        if (slots[ii].d_too_large)
            CUDA_CHECK(cudaFree(slots[ii].d_too_large));
        if (slots[ii].h_count)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_count));
        if (slots[ii].h_too_large)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_too_large));
        if (slots[ii].h_results)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_results));
        if (slots[ii].h_subharmonics_desc)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_subharmonics_desc));
        if (slots[ii].h_grouped_tasks)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_grouped_tasks));
        if (slots[ii].h_grouped_tiles)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_grouped_tiles));
    }
    free(slots);
}

static int drain_result_slot(AccelSearchResultSlot *slot,
                             const AccelSearchDrainCtx *ctx,
                             GSList **cands_ptr, int wait)
{
    cudaError_t event_status;
    unsigned long long int search_num;
    int timing_enabled = accel_batch_timing_enabled_lib();
    int ready_before_wait = -1;
    long long wait_start_ms = 0;
    long long wait_ms = 0;
    long long drain_start_ms = 0;
    long long drain_cpu_ms = 0;
    AccelDrainTiming detail = {0};

    if (!slot->in_use)
        return 1;

    if (timing_enabled)
    {
        event_status = cudaEventQuery(slot->ready_event);
        if (event_status == cudaSuccess)
            ready_before_wait = 1;
        else if (event_status == cudaErrorNotReady)
            ready_before_wait = 0;
        else
            CUDA_CHECK(event_status);
        wait_start_ms = timeInMilliseconds();
    }

    if (wait)
    {
        accel_nvtx_push("result_slot_wait");
        CUDA_CHECK(cudaEventSynchronize(slot->ready_event));
        accel_nvtx_pop();
    }
    else
    {
        event_status = cudaEventQuery(slot->ready_event);
        if (event_status == cudaErrorNotReady)
            return 0;
        CUDA_CHECK(event_status);
    }

    if (timing_enabled)
    {
        wait_ms = timeInMilliseconds() - wait_start_ms;
        drain_start_ms = timeInMilliseconds();
    }

    search_num = slot->h_count[0];
    if (search_num > (unsigned long long int)ctx->max_searchnum)
        search_num = (unsigned long long int)ctx->max_searchnum;

    if (slot->h_too_large[0])
    {
        if (timing_enabled)
        {
            drain_cpu_ms = timeInMilliseconds() - drain_start_ms;
            accel_print_batch_timing(slot, ctx, search_num,
                                     ready_before_wait, wait_ms,
                                     drain_cpu_ms, detail);
        }
        return -1;
    }

    if (search_num > 0)
    {
        // Time host waits separately from sorting and candidate list updates.
        double start_ms = timing_enabled ? monotonic_ms() : 0.0;
        finalize_search_sigmas(slot->d_results, search_num,
                               ctx->fundamental_size,
                               ctx->single_batch_size,
                               ctx->numharmstages,
                               ctx->copy_stream);
        accel_nvtx_push("chunk_result_copy");
        CUDA_CHECK(cudaMemcpyAsync(slot->h_results, slot->d_results,
                                   (size_t)search_num * sizeof(SearchValue),
                                   cudaMemcpyDeviceToHost, ctx->copy_stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx->copy_stream));
        accel_nvtx_pop();
        if (ctx->chunk_result_bytes != NULL)
            *ctx->chunk_result_bytes +=
                (long long)search_num * (long long)sizeof(SearchValue);

        if (timing_enabled)
        {
            double now = monotonic_ms();
            detail.finalize_copy_sync_ms = now - start_ms;
            start_ms = now;
        }
        if (search_num > 1)
        {
            accel_nvtx_push("chunk_sort");
            qsort(slot->h_results, (size_t)search_num, sizeof(SearchValue),
                  compare_searchvalue_index_asc);
            accel_nvtx_pop();
        }

        if (timing_enabled)
        {
            double now = monotonic_ms();
            detail.sort_ms = now - start_ms;
            start_ms = now;
        }
        accel_nvtx_push("chunk_insert");
        *cands_ptr = insert_searchvalue_chunk_to_cands(
            ctx->fundamental_numrs, ctx->fundamental_numzs,
            ctx->fundamental_numws, ctx->fundamental_rlos,
            ctx->fundamental_zlo, ctx->fundamental_wlo,
            ctx->proper_batch_size, ctx->fundamental_rlos_count,
            ctx->numindeps_host, *cands_ptr, slot->h_results, search_num,
            ctx->single_batch_size, ctx->numharmstages);
        accel_nvtx_pop();
        if (timing_enabled)
            detail.insert_ms = monotonic_ms() - start_ms;
    }

    if (timing_enabled)
    {
        drain_cpu_ms = timeInMilliseconds() - drain_start_ms;
        accel_print_batch_timing(slot, ctx, search_num, ready_before_wait,
                                 wait_ms, drain_cpu_ms, detail);
    }

    slot->in_use = 0;
    return 1;
}

static accel_gpu_runtime_key_t make_accel_gpu_runtime_key(const accelobs *obs,
                                                          subharminfo **subharminfs)
{
    accel_gpu_runtime_key_t key;

    memset(&key, 0, sizeof(key));
    key.valid = 1;
    key.numharmstages = obs->numharmstages;
    key.corr_uselen = obs->corr_uselen;
    key.fftlen = obs->fftlen;
    key.zhi = (int)obs->zhi;
    key.whi = (int)obs->whi;
    key.inmem = obs->inmem;
    key.single_loop = 1 << (obs->numharmstages - 1);
    key.fundamental_numzs = subharminfs[0][0].numkern_zdim;
    key.fundamental_numws = subharminfs[0][0].numkern_wdim;
    return key;
}

static int accel_gpu_runtime_key_equal(const accel_gpu_runtime_key_t *lhs,
                                       const accel_gpu_runtime_key_t *rhs)
{
    return lhs->valid == rhs->valid &&
           lhs->numharmstages == rhs->numharmstages &&
           lhs->corr_uselen == rhs->corr_uselen &&
           lhs->fftlen == rhs->fftlen &&
           lhs->zhi == rhs->zhi &&
           lhs->whi == rhs->whi &&
           lhs->inmem == rhs->inmem &&
           lhs->single_loop == rhs->single_loop &&
           lhs->fundamental_numzs == rhs->fundamental_numzs &&
           lhs->fundamental_numws == rhs->fundamental_numws;
}

static int prepare_persistent_runtime(accelobs *obs, subharminfo **subharminfs);

static int **alloc_offset_array_host(int numharmstages)
{
    int **offset_array = (int **)malloc((size_t)numharmstages * sizeof(int *));
    int ii;

    if (offset_array == NULL)
        return NULL;

    offset_array[0] = (int *)malloc(sizeof(int));
    if (offset_array[0] == NULL)
    {
        free(offset_array);
        return NULL;
    }
    for (ii = 1; ii < numharmstages; ii++)
    {
        int jj = 1 << ii;
        offset_array[ii] = (int *)malloc((size_t)jj * sizeof(int));
        if (offset_array[ii] == NULL)
        {
            while (--ii >= 1)
                free(offset_array[ii]);
            free(offset_array[0]);
            free(offset_array);
            return NULL;
        }
    }
    return offset_array;
}

static void free_offset_array_host(int **offset_array, int numharmstages)
{
    int ii;

    if (offset_array == NULL)
        return;

    free(offset_array[0]);
    for (ii = 1; ii < numharmstages; ii++)
        free(offset_array[ii]);
    free(offset_array);
}

static void ensure_runtime_device_buffer(void **ptr, size_t *capacity_bytes,
                                         size_t required_bytes)
{
    if (required_bytes == 0 || *capacity_bytes >= required_bytes)
        return;

    if (*ptr != NULL)
        CUDA_CHECK(cudaFree(*ptr));
    CUDA_CHECK(cudaMalloc(ptr, required_bytes));
    *capacity_bytes = required_bytes;
}

static void ensure_runtime_host_buffer(void **ptr, size_t *capacity_bytes,
                                       size_t required_bytes)
{
    void *tmp;
    size_t copy_bytes;

    if (required_bytes == 0 || *capacity_bytes >= required_bytes)
        return;

    CUDA_CHECK(cudaHostAlloc(&tmp, required_bytes, cudaHostAllocDefault));
    copy_bytes = (*capacity_bytes < required_bytes) ? *capacity_bytes : required_bytes;
    if (*ptr != NULL)
    {
        memcpy(tmp, *ptr, copy_bytes);
        CUDA_CHECK(cudaFreeHost(*ptr));
    }
    *capacity_bytes = required_bytes;
    *ptr = tmp;
}

static void ensure_runtime_plain_buffer(void **ptr, size_t *capacity_bytes,
                                        size_t required_bytes)
{
    void *tmp;

    if (required_bytes == 0 || *capacity_bytes >= required_bytes)
        return;

    tmp = realloc(*ptr, required_bytes);
    if (tmp == NULL)
    {
        fprintf(stderr, "Failed to grow accelsearch host buffer to %zu bytes\n",
                required_bytes);
        exit(EXIT_FAILURE);
    }
    *ptr = tmp;
    *capacity_bytes = required_bytes;
}

static void ensure_runtime_pinned_buffer(void **ptr, size_t required_bytes)
{
    if (*ptr != NULL)
        return;

    CUDA_CHECK(cudaHostAlloc(ptr, required_bytes, cudaHostAllocDefault));
}

static void ensure_fallback_result_buffers(accel_gpu_runtime_t *runtime,
                                           int persistent_runtime,
                                           cudaStream_t stream,
                                           size_t search_results_size,
                                           size_t chunk_host_bytes,
                                           SearchValue **search_results_base,
                                           SearchValue **search_results,
                                           unsigned long long int **search_nums,
                                           unsigned long long int **search_nums_host,
                                           int **d_too_large,
                                           int **too_large,
                                           SearchValue **chunk_host)
{
    if (persistent_runtime)
    {
        ensure_runtime_device_buffer((void **)&runtime->search_results_base,
                                     &runtime->search_results_bytes,
                                     search_results_size);
        ensure_runtime_host_buffer((void **)&runtime->chunk_host,
                                   &runtime->chunk_host_bytes,
                                   chunk_host_bytes);
        ensure_runtime_pinned_buffer((void **)&runtime->too_large_host,
                                     sizeof(int));
        ensure_runtime_pinned_buffer((void **)&runtime->search_nums_host,
                                     sizeof(unsigned long long int));
        if (runtime->d_too_large == NULL)
            CUDA_CHECK(cudaMalloc((void **)&runtime->d_too_large,
                                  sizeof(int)));
        if (runtime->search_nums == NULL)
            CUDA_CHECK(cudaMalloc((void **)&runtime->search_nums,
                                  sizeof(unsigned long long int)));

        *search_results_base = runtime->search_results_base;
        *search_results = runtime->search_results_base;
        *too_large = runtime->too_large_host;
        *d_too_large = runtime->d_too_large;
        *search_nums = runtime->search_nums;
        *search_nums_host = runtime->search_nums_host;
        *chunk_host = runtime->chunk_host;
    }
    else
    {
        if (*search_results_base == NULL)
        {
            CUDA_CHECK(cudaMallocAsync((void **)search_results_base,
                                       search_results_size, stream));
            *search_results = *search_results_base;
        }
        if (*too_large == NULL)
            CUDA_CHECK(cudaHostAlloc((void **)too_large, sizeof(int),
                                     cudaHostAllocDefault));
        if (*d_too_large == NULL)
            CUDA_CHECK(cudaMallocAsync((void **)d_too_large, sizeof(int),
                                       stream));
        if (*search_nums == NULL)
            CUDA_CHECK(cudaMalloc((void **)search_nums,
                                  sizeof(unsigned long long int)));
        if (*search_nums_host == NULL)
            CUDA_CHECK(cudaHostAlloc((void **)search_nums_host,
                                     sizeof(unsigned long long int),
                                     cudaHostAllocDefault));
        if (*chunk_host == NULL)
            CUDA_CHECK(cudaHostAlloc((void **)chunk_host, chunk_host_bytes,
                                     cudaHostAllocDefault));
    }

    **too_large = 0;
    (*search_nums_host)[0] = 0;
    CUDA_CHECK(cudaMemsetAsync(*d_too_large, 0, sizeof(int), stream));
    CUDA_CHECK(cudaMemsetAsync(*search_nums, 0,
                               sizeof(unsigned long long int), stream));
}

static void accelsearch_GPU_release_persistent_internal(void)
{
    accel_gpu_runtime_t *runtime = &g_accel_gpu_runtime;

    if (runtime->main_stream)
        CUDA_CHECK(cudaStreamSynchronize(runtime->main_stream));
    if (runtime->sub_stream)
        CUDA_CHECK(cudaStreamSynchronize(runtime->sub_stream));
    if (runtime->drain_stream)
        CUDA_CHECK(cudaStreamSynchronize(runtime->drain_stream));
#if ACCEL_STAGE_GROUPED_CUFFT
    free_grouped_layouts();
#endif
    if (g_result_slots != NULL)
    {
        free_result_slots(g_result_slots, g_result_slot_count);
        g_result_slots = NULL;
        g_result_slot_count = 0;
    }
    if (g_many_result_slots != NULL)
    {
        free_many_result_slots(g_many_result_slots,
                               g_many_result_slot_count);
        g_many_result_slots = NULL;
        g_many_result_slot_count = 0;
    }

    if (runtime->full_tmpdat_array)
        CUDA_CHECK(cudaFree(runtime->full_tmpdat_array));
    if (runtime->grouped_pdata_array)
        CUDA_CHECK(cudaFree(runtime->grouped_pdata_array));
    if (runtime->grouped_tasks_dev)
        CUDA_CHECK(cudaFree(runtime->grouped_tasks_dev));
    if (runtime->grouped_tiles_dev)
        CUDA_CHECK(cudaFree(runtime->grouped_tiles_dev));
    if (runtime->subharmonics_add)
        CUDA_CHECK(cudaFree(runtime->subharmonics_add));
    if (runtime->subharmonics_desc_dev)
        CUDA_CHECK(cudaFree(runtime->subharmonics_desc_dev));
    if (runtime->search_results_base)
        CUDA_CHECK(cudaFree(runtime->search_results_base));
    if (runtime->search_nums)
        CUDA_CHECK(cudaFree(runtime->search_nums));
    if (runtime->d_too_large)
        CUDA_CHECK(cudaFree(runtime->d_too_large));
    if (runtime->fkern_gpu)
        CUDA_CHECK(cudaFree(runtime->fkern_gpu));
    if (runtime->too_large_host)
        CUDA_CHECK(cudaFreeHost(runtime->too_large_host));
    if (runtime->search_nums_host)
        CUDA_CHECK(cudaFreeHost(runtime->search_nums_host));
    if (runtime->main_stream)
        CUDA_CHECK(cudaStreamDestroy(runtime->main_stream));
    if (runtime->sub_stream)
        CUDA_CHECK(cudaStreamDestroy(runtime->sub_stream));
    if (runtime->drain_stream)
        CUDA_CHECK(cudaStreamDestroy(runtime->drain_stream));

    if (runtime->subharmonics_add_host)
        CUDA_CHECK(cudaFreeHost(runtime->subharmonics_add_host));
    if (runtime->fundamentals_host)
        free(runtime->fundamentals_host);
    if (runtime->subharmonics_desc_host)
        free(runtime->subharmonics_desc_host);
    if (runtime->chunk_host)
        CUDA_CHECK(cudaFreeHost(runtime->chunk_host));
    free_offset_array_host(runtime->offset_array, runtime->key.numharmstages);
    clear_cache();
    free_inds_array();
    memset(runtime, 0, sizeof(*runtime));
}

void accelsearch_GPU_release_persistent(void)
{
    accelsearch_GPU_release_persistent_internal();
}

void accelsearch_GPU_prepare_persistent(accelobs *obs, subharminfo **subharminfs)
{
    (void)prepare_persistent_runtime(obs, subharminfs);
}

static int prepare_persistent_runtime(accelobs *obs, subharminfo **subharminfs)
{
    accel_gpu_runtime_t *runtime = &g_accel_gpu_runtime;
    accel_gpu_runtime_key_t next_key = make_accel_gpu_runtime_key(obs, subharminfs);

    if (runtime->main_stream == NULL)
        CUDA_CHECK(cudaStreamCreate(&runtime->main_stream));
    if (runtime->sub_stream == NULL)
        CUDA_CHECK(cudaStreamCreate(&runtime->sub_stream));
    if (runtime->drain_stream == NULL)
        CUDA_CHECK(cudaStreamCreate(&runtime->drain_stream));

    if (!accel_gpu_runtime_key_equal(&runtime->key, &next_key))
    {
        if (runtime->main_stream)
            CUDA_CHECK(cudaStreamSynchronize(runtime->main_stream));
        if (runtime->sub_stream)
            CUDA_CHECK(cudaStreamSynchronize(runtime->sub_stream));
        if (runtime->drain_stream)
            CUDA_CHECK(cudaStreamSynchronize(runtime->drain_stream));
        if (runtime->fkern_gpu)
        {
            CUDA_CHECK(cudaFree(runtime->fkern_gpu));
            runtime->fkern_gpu = NULL;
        }
        free_offset_array_host(runtime->offset_array, runtime->key.numharmstages);
        runtime->offset_array = alloc_offset_array_host(obs->numharmstages);
        if (runtime->offset_array == NULL)
        {
            fprintf(stderr, "Failed to allocate persistent accelsearch offsets\n");
            exit(EXIT_FAILURE);
        }
        runtime->fkern_gpu = fkern_host_to_dev(subharminfs, obs->numharmstages,
                                               runtime->offset_array);
        clear_cache();
        runtime->key = next_key;
        init_inds_array(next_key.single_loop * 2);
        return 1;
    }

    init_inds_array(next_key.single_loop * 2);
    return 0;
}

static void print_percent_complete(int current, int number, char *what, int reset)
{
    static int newper = 0, oldper = -1;

    if (reset)
    {
        oldper = -1;
        newper = 0;
    }
    else
    {
        newper = (int)(current / (float)(number) * 100.0);
        if (newper < 0)
            newper = 0;
        if (newper > 100)
            newper = 100;
        if (newper > oldper)
        {
            printf("\rAmount of %s complete = %3d%%", what, newper);
            fflush(stdout);
            oldper = newper;
        }
    }
}

// structures for Map key
typedef struct
{
    int harmtosum;
    int harm;
} MapKey;

typedef struct
{
    float startr;
    int harmtosum;
    int harm;
} StartrHarmTuple;

// structures for Map value
typedef struct
{
    // startr batch
    double *startr_array;
    double *lastr_array;
    // shi
    subharminfo *shi;
    // StartrHarmTuple idx batch
    StartrHarmTuple *tuple_array;
    int count;
} MapValue;

// structures for Map Entry
typedef struct
{
    MapKey key;
    MapValue value;
    ffdotpows_cu *subharmonics_batch; // Compute the array pointer for the resulting batch, and store it here for convenient release later
} MapEntry;

static inline int twon_to_index(int n);

static void init_wtile_subharminfo_view(subharminfo *view, subharminfo *base,
                                        int w_start, int w_count)
{
    *view = *base;
    view->numkern_wdim = w_count;
    view->numkern = base->numkern_zdim * w_count;
    view->kern = base->kern + w_start;
    view->zlo = base->zlo;
    view->wlo = view->kern[0][0].w;
    view->fundamental_zlo = base->fundamental_zlo;
    view->fundamental_numzs = base->fundamental_numzs;
}

static void subharm_wtile_span(subharminfo *base, double harm_fract,
                               int tile_wlo, int tile_numws,
                               int *w_start, int *w_count)
{
    int tile_whi = tile_wlo + (tile_numws - 1) * ACCEL_DW;
    int subw_lo = accel_calc_required_w_lib(harm_fract, tile_wlo);
    int subw_hi = accel_calc_required_w_lib(harm_fract, tile_whi);
    int base_wlo = base->kern[0][0].w;

    if (subw_hi < subw_lo)
    {
        int tmp = subw_lo;
        subw_lo = subw_hi;
        subw_hi = tmp;
    }
    *w_start = (subw_lo - base_wlo) / ACCEL_DW;
    *w_count = (subw_hi - subw_lo) / ACCEL_DW + 1;
}

static subharminfo **create_wtile_subharminfos(subharminfo **base,
                                               int numharmstages,
                                               int tile_w_start,
                                               int tile_numws)
{
    subharminfo **views =
        (subharminfo **)malloc((size_t)numharmstages * sizeof(*views));
    int tile_wlo = base[0][0].kern[tile_w_start][0].w;

    views[0] = (subharminfo *)calloc(2, sizeof(subharminfo));
    init_wtile_subharminfo_view(&views[0][0], &base[0][0],
                                tile_w_start, tile_numws);

    for (int stage = 1; stage < numharmstages; stage++)
    {
        int harmtosum = 1 << stage;
        views[stage] = (subharminfo *)calloc((size_t)harmtosum,
                                             sizeof(subharminfo));
        for (int harm = 1; harm < harmtosum; harm += 2)
        {
            subharminfo *base_shi = &base[stage][harm - 1];
            int sub_w_start;
            int sub_w_count;
            double harm_fract = (double)harm / (double)harmtosum;

            subharm_wtile_span(base_shi, harm_fract, tile_wlo, tile_numws,
                               &sub_w_start, &sub_w_count);
            init_wtile_subharminfo_view(&views[stage][harm - 1], base_shi,
                                        sub_w_start, sub_w_count);
        }
    }
    return views;
}

static void free_wtile_subharminfos(subharminfo **views, int numharmstages)
{
    if (views == NULL)
        return;
    for (int stage = 0; stage < numharmstages; stage++)
        free(views[stage]);
    free(views);
}

static subharminfo *subharminfo_for_map_key(subharminfo **shis, MapKey key)
{
    int stage = twon_to_index(key.harmtosum);
    return &shis[stage][key.harm - 1];
}

// Compare whether the two keys are equal
int compareKeys(MapKey *key1, MapKey *key2)
{
    return key1->harmtosum == key2->harmtosum &&
           key1->harm == key2->harm;
}

// search map
MapEntry *getMap(MapEntry *map, int map_size, MapKey key)
{
    for (int i = 0; i < map_size; i++)
    {
        if (compareKeys(&key, &map[i].key))
        {
            return &map[i];
        }
    }
    return NULL; // If no matching key is found, return NULL
}

void freeMap(MapEntry *map, int *map_size)
{
    for (int i = 0; i < *map_size; i++)
    {
        free(map[i].value.startr_array);
        free(map[i].value.lastr_array);
        free(map[i].value.tuple_array);
    }
}

// insert or update map
void insertOrUpdateMap(MapEntry *map, int *map_size, MapKey key, float startr, float lastr, subharminfo *shi, int harmtosum, int harm, int max_map_size)
{
    // Search the map for a matching key
    for (int i = 0; i < *map_size; i++)
    {
        if (compareKeys(&key, &map[i].key))
        {
            // if a matching key is found, update the entry
            map[i].value.startr_array[map[i].value.count] = startr;
            map[i].value.lastr_array[map[i].value.count] = lastr;
            map[i].value.tuple_array[map[i].value.count] = (StartrHarmTuple){startr, harmtosum, harm};
            map[i].value.count += 1;
            return;
        }
    }
    // if no matching key is found, add a new entry
    if (*map_size < max_map_size)
    {
        map[*map_size].key = key;
        map[*map_size].value.startr_array[0] = startr;
        map[*map_size].value.lastr_array[0] = lastr;
        map[*map_size].value.shi = shi;
        map[*map_size].value.tuple_array[0] = (StartrHarmTuple){startr, harmtosum, harm};
        map[*map_size].value.count += 1;
        (*map_size)++;
    }
    else
    {
        // handle the case of map overflow
        printf("Map overflow\n");
    }
}

static int rerun_search_batch_sync(
    accelobs *obs_ptr,
    accelobs *obs,
    subharminfo **subharminfs,
    MapEntry *map,
    int map_size,
    int batch_start,
    int current_batch,
    int current_batch_size,
    int proper_batch_size,
    int single_loop,
    int fundamental_numrs,
    int fundamental_numzs,
    int fundamental_numws,
    int fundamental_zlo,
    int fundamental_wlo,
    long long fundamental_size,
    long long single_batch_size,
    long long *fundamental_rlos,
    double *numindeps_host,
    int **offset_array,
    fcomplex *fkern_gpu,
    fcomplex *full_tmpdat_array,
    SubharmonicMap *subharmonics_add,
    SubharmonicMap *subharmonics_add_host,
    ffdotpows_cu *fundamentals_host,
    ffdotpows_cu *subharmonics_desc_host,
    SearchValue *search_results,
    unsigned long long int *search_nums,
    unsigned long long int *search_nums_host,
    int *d_too_large,
    int *too_large,
    SearchValue *chunk_host,
    int max_searchnum,
    cudaStream_t main_stream,
    GSList **cands_ptr,
    long long *chunk_iterations,
    long long *chunk_result_bytes)
{
    int stage, harmtosum, harm;
    int kk = 0, num_expand = 0;
    int chunk_size = fundamental_numrs;
    int kk_start = 0;
    double *startr_array = map[0].value.startr_array;
    double *lastr_array = map[0].value.lastr_array;
    ffdotpows_cu *fundamentals = fundamentals_host;
    (void)fundamental_size;

    fprintf(stderr,
            "WARNING: accelsearch result buffer overflow for batch %d; rerunning that batch with synchronous chunk fallback.\n",
            current_batch);

    subharm_fderivs_vol_cu_batch(
        fundamentals, 1, 1, startr_array + batch_start,
        lastr_array + batch_start, &subharminfs[0][0], obs_ptr,
        main_stream, full_tmpdat_array, full_tmpdat_array,
        current_batch_size, fkern_gpu, 0, batch_start);

    for (int ib = 0; ib < current_batch_size; ib++)
        fundamental_rlos[batch_start + ib] = fundamentals[ib].rlo;

    for (stage = 1; stage < obs->numharmstages; stage++)
    {
        harmtosum = 1 << stage;
        num_expand += harmtosum / 2;
        for (harm = 1; harm < harmtosum; harm += 2)
        {
            MapKey k = {harmtosum, harm};
            MapEntry *map_entry = getMap(map, map_size, k);
            ffdotpows_cu *subharmonics_batch =
                subharmonics_desc_host + ((size_t)kk * (size_t)proper_batch_size);

            if (map_entry == NULL)
            {
                fprintf(stderr, "map_entry should not be null\n");
                return 1;
            }

            subharm_fderivs_vol_cu_batch(
                subharmonics_batch, map_entry->key.harmtosum,
                map_entry->key.harm, map_entry->value.startr_array + batch_start,
                map_entry->value.lastr_array + batch_start,
                subharminfo_for_map_key(subharminfs, map_entry->key),
                obs_ptr, main_stream, full_tmpdat_array, full_tmpdat_array,
                current_batch_size, fkern_gpu + offset_array[stage][harm - 1],
                kk, batch_start);

            for (int ii = 0; ii < current_batch_size; ii++)
            {
                subharmonics_add_host[kk * current_batch_size + ii].harm_fract = kk;
                subharmonics_add_host[kk * current_batch_size + ii].subharmonic_numrs = subharmonics_batch[ii].numrs;
                subharmonics_add_host[kk * current_batch_size + ii].subharmonic_numzs = subharmonics_batch[ii].numzs;
                subharmonics_add_host[kk * current_batch_size + ii].subharmonic_powers = subharmonics_batch[ii].powers;
                subharmonics_add_host[kk * current_batch_size + ii].subharmonic_rinds = subharmonics_batch[ii].rinds;
                subharmonics_add_host[kk * current_batch_size + ii].subharmonic_zinds = subharmonics_batch[ii].zinds;
                subharmonics_add_host[kk * current_batch_size + ii].subharmonic_wlo = subharmonics_batch[ii].wlo;
            }
            kk++;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(
        subharmonics_add, subharmonics_add_host,
        (size_t)(single_loop * current_batch_size) * sizeof(SubharmonicMap),
        cudaMemcpyHostToDevice, main_stream));

    accel_nvtx_push("fuse_search_fallback_chunks");
    while (kk_start < fundamental_numrs)
    {
        int kk_count = MIN(chunk_size, fundamental_numrs - kk_start);
        unsigned long long int search_num;

        if (chunk_iterations != NULL)
            (*chunk_iterations)++;
        CUDA_CHECK(cudaMemsetAsync(search_nums, 0,
                                   sizeof(unsigned long long int),
                                   main_stream));
        CUDA_CHECK(cudaMemsetAsync(d_too_large, 0, sizeof(int), main_stream));
        accel_nvtx_push("fuse_search");
        fuse_add_search_batch(fundamentals, subharmonics_add,
                              (obs->numharmstages - 1), current_batch_size,
                              main_stream, search_results, search_nums,
                              (long long)(current_batch * single_batch_size),
                              proper_batch_size, max_searchnum, d_too_large,
                              kk_start, kk_count);
        accel_nvtx_pop();
        CUDA_CHECK(cudaMemcpyAsync(too_large, d_too_large, sizeof(int),
                                   cudaMemcpyDeviceToHost, main_stream));
        CUDA_CHECK(cudaMemcpyAsync(search_nums_host, search_nums,
                                   sizeof(unsigned long long int),
                                   cudaMemcpyDeviceToHost, main_stream));
        accel_nvtx_push("chunk_count_sync_fallback");
        CUDA_CHECK(cudaStreamSynchronize(main_stream));
        accel_nvtx_pop();

        if (too_large[0])
        {
            if (kk_count > 1)
            {
                chunk_size = MAX(1, kk_count / 2);
                continue;
            }
            fprintf(stderr,
                    "ERROR: candidate buffer overflow remains at kk=%d even with kk_count=1.\n",
                    kk_start);
            accel_nvtx_pop();
            return 1;
        }

        search_num = search_nums_host[0];
        if (search_num > (unsigned long long int)max_searchnum)
            search_num = (unsigned long long int)max_searchnum;

        if (search_num > 0)
        {
            finalize_search_sigmas(search_results, search_num,
                                   fundamental_size, single_batch_size,
                                   obs->numharmstages, main_stream);
            CUDA_CHECK(cudaStreamSynchronize(main_stream));
            accel_nvtx_push("chunk_result_copy");
            CUDA_CHECK(cudaMemcpy(chunk_host, search_results,
                                  (size_t)search_num * sizeof(SearchValue),
                                  cudaMemcpyDeviceToHost));
            accel_nvtx_pop();
            if (chunk_result_bytes != NULL)
                *chunk_result_bytes +=
                    (long long)search_num * (long long)sizeof(SearchValue);

            if (search_num > 1)
            {
                accel_nvtx_push("chunk_sort");
                qsort(chunk_host, (size_t)search_num, sizeof(SearchValue),
                      compare_searchvalue_index_asc);
                accel_nvtx_pop();
            }

            accel_nvtx_push("chunk_insert");
            *cands_ptr = insert_searchvalue_chunk_to_cands(
                fundamental_numrs, fundamental_numzs, fundamental_numws,
                fundamental_rlos, fundamental_zlo, fundamental_wlo,
                proper_batch_size, (size_t)(batch_start + current_batch_size),
                numindeps_host, *cands_ptr, chunk_host, search_num,
                single_batch_size, obs->numharmstages);
            accel_nvtx_pop();
        }

        if (search_num < (unsigned long long int)(max_searchnum / 4) &&
            chunk_size < fundamental_numrs)
        {
            int grown_chunk = chunk_size * 2;
            if (grown_chunk <= 0)
                grown_chunk = fundamental_numrs;
            chunk_size = MIN(fundamental_numrs, grown_chunk);
        }
        else if (search_num > ((unsigned long long int)max_searchnum * 9ULL / 10ULL) &&
                 kk_count > 1)
        {
            chunk_size = MAX(1, kk_count / 2);
        }
        kk_start += kk_count;
    }
    accel_nvtx_pop();

    free_subharmonic_cu_batch(subharmonics_add_host, current_batch_size,
                              num_expand, main_stream);
    free_ffdotpows_cu_batch(fundamentals, current_batch_size, main_stream);
    return 0;
}

#define FLOAT_EPSILON 1e-6 // this value can be adjusted as needed

// print the map to a file
void printMapToFile(const char *filename, MapEntry map[], int map_size)
{
    FILE *file = fopen(filename, "w");
    if (file == NULL)
    {
        perror("Error opening file");
        return;
    }

    for (int i = 0; i < map_size; i++)
    {
        fprintf(file, "MapEntry %d:\n", i);

        fprintf(file, "  Key: harmtosum=%d, harm=%d, shi=%p\n",
                map[i].key.harmtosum, map[i].key.harm, (void *)map[i].value.shi);

        fprintf(file, "  Values:\n");
        for (int j = 0; j < map[i].value.count; j++)
        {
            fprintf(file, "    startr: %f, lastr: %f, tuple: (startr: %f, harmtosum: %d, harm: %d)\n",
                    map[i].value.startr_array[j], map[i].value.lastr_array[j],
                    map[i].value.tuple_array[j].startr, map[i].value.tuple_array[j].harmtosum, map[i].value.tuple_array[j].harm);
        }
        fprintf(file, "\n");
    }

    fclose(file);
}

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

int compare_ffdotpows_cu(ffdotpows_cu *a, ffdotpows_cu *b)
{
    if (a->rlo != b->rlo || a->zlo != b->zlo || a->wlo != b->wlo ||
        a->numrs != b->numrs || a->numzs != b->numzs || a->numws != b->numws)
    {
        return 1; // Basic type fields not match
    }

    for (int i = 0; i < a->numrs; ++i)
    {
        if (a->rinds[i] != b->rinds[i])
        {
            return 1; // rinds not match
        }
    }

    for (int i = 0; i < a->numzs; ++i)
    {
        if (a->zinds[i] != b->zinds[i])
        {
            return 1; // zinds not match
        }
    }

    int totalPowers = a->numrs * a->numzs * a->numws;
    float *a_powers_host = (float *)malloc(totalPowers * sizeof(float));
    float *b_powers_host = (float *)malloc(totalPowers * sizeof(float));

    if (a_powers_host == NULL || b_powers_host == NULL)
    {
        fprintf(stderr, "Memory allocation failed\n");
        free(a_powers_host);
        free(b_powers_host);
        return 1;
    }

    // Copy from GPU memory to Host memory
    cudaMemcpy(a_powers_host, a->powers, totalPowers * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(b_powers_host, b->powers, totalPowers * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < totalPowers; ++i)
    {
        if (a_powers_host[i] != b_powers_host[i])
        {
            free(a_powers_host);
            free(b_powers_host);
            return 1; // powers not match
        }
    }

    free(a_powers_host);
    free(b_powers_host);
    return 0; // All fields match
}

void accelsearch_CPU1(int argc, char *argv[], subharminfo ***subharminfs_ptr, accelobs *obs_ptr, infodata *idata_ptr, Cmdline **cmd_ptr)
{
    int ii;
    subharminfo **subharminfs = NULL;
    accelobs obs;
    infodata idata;
    Cmdline *cmd;

    // cudaFree(0);
    /* Call usage() if we have no command line arguments */

    if (argc == 1)
    {
        Program = argv[0];
        printf("\n");
        usage();
        exit(1);
    }

    /* Parse the command line using the excellent program Clig */

    cmd = parseCmdline(argc, argv);
    *cmd_ptr = cmd;

    if (cmd->listP)
    {
        fprintf(stderr,
                "%s: -list is only supported by accelsearch_cu_list; please rerun with that binary\n",
                Program);
        exit(EXIT_FAILURE);
    }

#ifdef DEBUG
    showOptionValues();
#endif

    /* Create the accelobs structure */
    create_accelobs(&obs, &idata, cmd, 1);
    *obs_ptr = obs;
    *idata_ptr = idata;

    /* Zap birdies if requested and if in memory */
    if (cmd->zaplistP && !obs.mmap_file && obs.fft)
    {
        int numbirds;
        double *bird_lobins, *bird_hibins, hibin;

        /* Read the Standard bird list */
        numbirds = get_birdies(cmd->zaplist, obs.T, cmd->baryv,
                               &bird_lobins, &bird_hibins);

        /* Zap the birdies */
        printf("Zapping them using a barycentric velocity of %.5gc.\n\n",
               cmd->baryv);
        hibin = obs.N / 2;
        for (ii = 0; ii < numbirds; ii++)
        {
            if (bird_lobins[ii] >= hibin)
                break;
            if (bird_hibins[ii] >= hibin)
                bird_hibins[ii] = hibin - 1;
            zapbirds(bird_lobins[ii], bird_hibins[ii], obs.numbins,
                     NULL, obs.fft, 0);
        }

        vect_free(bird_lobins);
        vect_free(bird_hibins);
    }

    /* Generate the correlation kernels */

    {
        int single_loop = 1 << (obs.numharmstages - 1);
        int w_tile_width = obs.numw ? accel_w_tile_width_lib(obs.numw,
                                                             single_loop)
                                    : obs.numw;
        int z_tile_width = accel_z_tile_width_lib(obs.numz);
        int defer_kernels = (obs.numw && w_tile_width < obs.numw) ||
                            (z_tile_width < obs.numz);

        if (defer_kernels)
        {
            printf("\nDeferring correlation kernels to GPU parameter tiles "
                   "(%d of %d z planes, %d of %d w planes per tile).\n",
                   z_tile_width, obs.numz,
                   obs.numw ? w_tile_width : 0, obs.numw);
        }
        else
        {
            printf("\nGenerating correlation kernels:\n");
            subharminfs = create_subharminfos(&obs);
        }
    }
    *subharminfs_ptr = subharminfs;

    if (cmd->ncpus > 1)
    {
#ifdef _OPENMP
        set_openmp_numthreads(cmd->ncpus);
#endif
    }
    else
    {
#ifdef _OPENMP
        omp_set_num_threads(1); // Explicitly turn off OpenMP
#endif
        // printf("Starting the search.\n\n");
    }

    /* Don't use the *.txtcand files on short in-memory searches */
    if (!obs.dat_input)
    {
        printf("  Working candidates in a test format are in '%s'.\n\n",
               obs.workfilenm);
    }

    /* Function pointers to make code a bit cleaner */
    void (*fund_to_ffdot)() = NULL;
    void (*inmem_add_subharm)() = NULL;
    if (obs.inmem)
    {
        if (cmd->otheroptP)
        {
            fund_to_ffdot = &fund_to_ffdotplane_trans;
            inmem_add_subharm = &inmem_add_ffdotpows_trans;
        }
        else
        {
            fund_to_ffdot = &fund_to_ffdotplane;
            inmem_add_subharm = &inmem_add_ffdotpows;
        }
    }
    else
    {
        if (cmd->otheroptP)
        {
            printf("otheroptP is not supported\n");
            exit(-1);
        }
    }
}

static int accelsearch_GPU_impl(accelobs *obs_ptr, subharminfo **subharminfs,
                                GSList **cands_ptr, Cmdline *cmd,
                                int full_result_buffer)
{
    accelobs obs = *obs_ptr;
    int rstep;
    GSList *cands = NULL;
    int requested_persistent_runtime = (cmd != NULL && cmd->keep_subharminfs);
    int persistent_runtime = requested_persistent_runtime;
    int lazy_tiling = (subharminfs == NULL);
    accel_gpu_runtime_t *runtime = NULL;
    int gpu_status = 0;
    long long chunk_result_bytes = 0;
    long long chunk_iterations = 0;
#if ACCEL_STAGE_GROUPED_CUFFT
    unsigned long long layout_builds_before = g_grouped_layout_builds;
    unsigned long long layout_reuses_before = g_grouped_layout_reuses;
#endif
    cudaStream_t main_stream = NULL;
    cudaStream_t sub_stream = NULL;
    cudaStream_t drain_stream = NULL;
    fcomplex *fkern_gpu = NULL;
    int **offset_array = NULL;
    /* The step-size of blocks to walk through the input data */
    rstep = obs.corr_uselen * ACCEL_DR;

    // Init subw_host，powcuts_host，numharms_host，numindeps_host
    int single_loop = 1 << (obs.numharmstages - 1);
    int fundamental_wlo = NEAREST_INT(ACCEL_RDW * obs.wlo) * ACCEL_DW;
    int fundamental_zlo = NEAREST_INT(ACCEL_RDZ * obs.zlo) * ACCEL_DZ;
    int fundamental_numws = lazy_tiling ? (obs.numw ? obs.numw : 1)
                                        : subharminfs[0][0].numkern_wdim;
    int fundamental_numzs = lazy_tiling ? obs.numz : subharminfs[0][0].numkern_zdim;
    int fundamental_numrs = obs.corr_uselen;
    int w_tile_width = obs.numw ? accel_w_tile_width_lib(fundamental_numws,
                                                         single_loop)
                                : fundamental_numws;
    int z_tile_width = accel_z_tile_width_lib(fundamental_numzs);
    int use_w_tiling = obs.numw && w_tile_width < fundamental_numws;
    int use_z_tiling = z_tile_width < fundamental_numzs;
    int use_param_tiling = use_w_tiling || use_z_tiling;
    const int replay_grouped_hits = ACCEL_STAGE_ACCUMULATOR && ACCEL_STAGE_GROUPED_CUFFT &&
        !use_param_tiling && obs.numw == 0 && fundamental_numzs > 1 &&
        (obs.numharmstages == 6 ||
         (obs.numharmstages == 5 && fundamental_numzs == 201)) &&
        !full_result_buffer;
    int *subw_host = malloc((size_t)single_loop * (size_t)fundamental_numws *
                            sizeof(*subw_host));
    float *powcuts_host =
        (float *)malloc((size_t)obs.numharmstages * sizeof(*powcuts_host));
    int *numharms_host =
        (int *)malloc((size_t)obs.numharmstages * sizeof(*numharms_host));
    double *numindeps_host =
        (double *)malloc((size_t)obs.numharmstages * sizeof(*numindeps_host));
    persistent_runtime = requested_persistent_runtime && !use_param_tiling &&
                         !lazy_tiling;
    runtime = persistent_runtime ? &g_accel_gpu_runtime : NULL;

    for (int ss = 0; ss < obs.numharmstages; ss++)
    {
        int hs = ss > 0 ? (1 << ss) : 1;
        powcuts_host[ss] = obs.powcut[twon_to_index(hs)];
        numharms_host[ss] = hs;
        numindeps_host[ss] = (double)obs.numindep[twon_to_index(hs)];
    }
    fill_subw_host_for_w_tile(subw_host, obs.numharmstages,
                              fundamental_numws, fundamental_wlo);
    if (use_w_tiling)
        fprintf(stderr,
                "[accel_wtile] splitting %d w planes into tiles of %d\n",
                fundamental_numws, w_tile_width);
    if (use_z_tiling)
        fprintf(stderr,
                "[accel_ztile] splitting %d z planes into tiles of %d\n",
                fundamental_numzs, z_tile_width);

    if (persistent_runtime)
    {
        (void)prepare_persistent_runtime(&obs, subharminfs);
        main_stream = runtime->main_stream;
        sub_stream = runtime->sub_stream;
        drain_stream = runtime->drain_stream;
        fkern_gpu = runtime->fkern_gpu;
        offset_array = runtime->offset_array;
    }
    else
    {
        CUDA_CHECK(cudaStreamCreate(&main_stream));
        CUDA_CHECK(cudaStreamCreate(&sub_stream));
        CUDA_CHECK(cudaStreamCreate(&drain_stream));
    }

    // Copy to the GPU. Since it occupies less space than the GPU constant memory size, place it in the GPU constant memory
    if (!use_param_tiling)
        init_constant_device(subw_host, single_loop * fundamental_numws,
                             powcuts_host, numharms_host, numindeps_host,
                             obs.numharmstages);

    if (!persistent_runtime && !use_param_tiling)
    {
        offset_array = alloc_offset_array_host(obs.numharmstages);
        if (offset_array == NULL)
        {
            fprintf(stderr, "Failed to allocate accelsearch offset metadata\n");
            exit(EXIT_FAILURE);
        }
        fkern_gpu = fkern_host_to_dev(subharminfs, obs.numharmstages, offset_array);
        /* Allocate 2× power slots for dual-stream fuse overlap.
         * Set A uses indices [0, single_loop), set B uses [single_loop, 2*single_loop).
         */
        init_inds_array(single_loop * 2);
    }
    else if (use_param_tiling)
    {
        init_inds_array(single_loop * 2);
    }

    /* Start the main search loop */
    {
        int max_map_size = (1 << obs.numharmstages);
        MapEntry map[max_map_size];
        double startr, lastr, nextr;

        int map_array_size = (int)(((double)obs.highestbin - obs.rlo) / ((double)obs.corr_uselen * ACCEL_DR)) + 1;
        for (int i = 0; i < max_map_size; i++)
        {
            map[i].value.startr_array = malloc(map_array_size * sizeof(double));
            map[i].value.lastr_array = malloc(map_array_size * sizeof(double));
            map[i].value.tuple_array = malloc(map_array_size * sizeof(StartrHarmTuple));
            map[i].value.count = 0;
        }

        /* Populate the saved F-Fdot plane at low freqs for in-memory
         * searches of harmonics that are below obs.rlo */
        if (obs.inmem)
        {
            printf("inmem is not supported\n");
            exit(-1);
        }

        int stage, harmtosum, harm;
        int map_size = 0;
        // Start collecting batch data
        startr = obs.rlo;
        lastr = 0;
        nextr = 0;
        int fundamental_cnt = 0;
        while (startr + rstep < obs.highestbin)
        {
            fundamental_cnt++;
            nextr = startr + rstep;
            lastr = nextr - ACCEL_DR;
            if (obs.numharmstages > 1)
            {
                for (stage = 1; stage < obs.numharmstages; stage++)
                {
                    harmtosum = 1 << stage;
                    for (harm = 1; harm < harmtosum; harm += 2)
                    {
                        subharminfo *shi = lazy_tiling
                                               ? NULL
                                               : &subharminfs[stage][harm - 1];
                        MapKey key = {harmtosum, harm};
                        assert(map_size < max_map_size);
                        insertOrUpdateMap(map, &map_size, key, startr, lastr, shi, harmtosum, harm, max_map_size);
                    }
                }
            }
            startr = nextr;
        }

        int w_tile_step = use_w_tiling ? w_tile_width : fundamental_numws;
        int z_tile_step = use_z_tiling ? z_tile_width : fundamental_numzs;
        int tile_max_ws = use_w_tiling ? w_tile_width : fundamental_numws;
        int tile_max_zs = use_z_tiling ? z_tile_width : fundamental_numzs;

        fcomplex *full_tmpdat_array = NULL;
#if ACCEL_STAGE_GROUPED_CUFFT
        fcomplex *grouped_pdata_array = NULL;
        AccelFftAccumulateTask *grouped_tasks_dev = NULL;
        size_t grouped_task_bytes = 0;
        size_t grouped_pdata_bytes = 0;
        size_t grouped_tmpdat_bytes = 0;
        int grouped_stage_task_capacity = MAX(1, single_loop / 2);
        int grouped_cufft_enabled = (obs.numw == 0);
        int grouped_prepare_enabled = 0;
        int grouped_early_pass = 0;
        /* Keep the largest stage separate: H16 may combine stages 1--3
         * and H32 stages 1--4 without enlarging either convolution buffer. */
        const int early_last_stage = obs.numharmstages - 2;
        int grouped_pre_bt = ACCEL_GROUPED_PRE_BT;
#endif
        SubharmonicMap *subharmonics_add = NULL;
        SubharmonicMap *subharmonics_add_host = NULL;
        ffdotpows_cu *subharmonics_desc_dev = NULL;
        ffdotpows_cu *fundamentals_host = NULL;
        ffdotpows_cu *subharmonics_desc_host = NULL;
        SearchValue *search_results_base = NULL;
        AccelSearchResultSlot *result_slots = NULL;
        int result_slot_count = 0;
        int proper_batch_size = 0;
        int max_searchnum = 0;
        long long search_results_size = 0;
        size_t chunk_host_bytes = 0;
        int *too_large = NULL;
        int *d_too_large = NULL;
        SearchValue *search_results = NULL;
        unsigned long long int *search_nums = NULL;
        unsigned long long int *search_nums_host = NULL;
        SearchValue *chunk_host = NULL;
        cudaEvent_t subharm_done_event = NULL;

        CUDA_CHECK(cudaEventCreateWithFlags(&subharm_done_event,
                                            cudaEventDisableTiming));

        for (int w_tile_start = 0;
             w_tile_start < fundamental_numws && !gpu_status;
             w_tile_start += w_tile_step)
        {
            int active_numws = use_w_tiling
                                   ? MIN(w_tile_width,
                                         fundamental_numws - w_tile_start)
                                   : fundamental_numws;

            for (int z_tile_start = 0;
                 z_tile_start < fundamental_numzs && !gpu_status;
                 z_tile_start += z_tile_step)
            {
                subharminfo **active_subharminfs = subharminfs;
                int **active_offset_array = offset_array;
                fcomplex *active_fkern_gpu = fkern_gpu;
                int active_numzs = use_z_tiling
                                       ? MIN(z_tile_width,
                                             fundamental_numzs - z_tile_start)
                                       : fundamental_numzs;

                if (use_param_tiling)
                {
                    if (lazy_tiling)
                        active_subharminfs = create_subharminfos_cu_tile(
                            &obs,
                            fundamental_zlo + z_tile_start * ACCEL_DZ,
                            active_numzs,
                            fundamental_wlo + w_tile_start * ACCEL_DW,
                            active_numws);
                    else
                        active_subharminfs = create_wtile_subharminfos(
                            subharminfs, obs.numharmstages, w_tile_start,
                            active_numws);
                    active_offset_array = alloc_offset_array_host(obs.numharmstages);
                    if (active_offset_array == NULL)
                    {
                        fprintf(stderr, "Failed to allocate accelsearch tile offsets\n");
                        exit(EXIT_FAILURE);
                    }
                    active_fkern_gpu = fkern_host_to_dev(active_subharminfs,
                                                         obs.numharmstages,
                                                         active_offset_array);
                    fill_subw_host_for_w_tile(subw_host, obs.numharmstages,
                                              active_numws,
                                              active_subharminfs[0][0].wlo);
                    init_constant_device(subw_host, single_loop * active_numws,
                                         powcuts_host, numharms_host,
                                         numindeps_host, obs.numharmstages);
                }

                {
            subharminfo **subharminfs = active_subharminfs;
            int **offset_array = active_offset_array;
            fcomplex *fkern_gpu = active_fkern_gpu;
            int fundamental_numws = subharminfs[0][0].numkern_wdim;
            int fundamental_numzs = subharminfs[0][0].numkern_zdim;
            int fundamental_zlo = subharminfs[0][0].zlo;
            int fundamental_wlo = subharminfs[0][0].wlo;
            long long fundamental_size =
                (long long)fundamental_numrs * (long long)fundamental_numzs *
                (long long)fundamental_numws;

        if (result_slots == NULL)
        {
        // Batch processing, map_size=15
        int batch_size_max = 0, ws_len_max = 0, zs_len_max = 0, fft_len_max = 0;
#if ACCEL_STAGE_GROUPED_CUFFT
        long long grouped_pdata_elems_max = 0;
        long long grouped_tmpdat_elems_max = 0;
        /* grouped_cufft_enabled already set */
#endif
        /*
         * First-Principles Dimension Calculation:
         * When parameter tiling is enabled (use_param_tiling), only active_subharminfs
         * (the current tile) is processed on the GPU. Sizing against the global subharminfs
         * was a legacy bug that over-estimated memory by tile_count times and prompted
         * artificial defensive capping. We bind dimensions directly to the active kernel set.
         */
        subharminfo **effective_subharminfs = use_param_tiling ? active_subharminfs : subharminfs;
        subharminfo *shii = &effective_subharminfs[0][0];
        ws_len_max = tile_max_ws;
        zs_len_max = tile_max_zs;
        fft_len_max = shii->kern[0][0].fftlen;

        for (int i = 0; i < map_size; i++)
        {
            subharminfo *map_shi = subharminfo_for_map_key(effective_subharminfs,
                                                           map[i].key);
            fft_len_max = MAX(map_shi->kern[0][0].fftlen, fft_len_max);
            zs_len_max = MAX(map_shi->numkern_zdim, zs_len_max);
            ws_len_max = MAX(map_shi->numkern_wdim, ws_len_max);
            batch_size_max = MAX(map[i].value.count, batch_size_max);
        }
#if ACCEL_STAGE_GROUPED_CUFFT
        grouped_prepare_enabled = grouped_cufft_enabled &&
            !use_param_tiling && accel_grouped_prepare_enabled(obs_ptr, fft_len_max);
#endif
        proper_batch_size = MIN(cmd->batchsize, batch_size_max);
        proper_batch_size = choose_auto_batch_size_lib(
            proper_batch_size, batch_size_max, fft_len_max, ws_len_max,
            zs_len_max, single_loop);
        long long array_size = proper_batch_size * sizeof(fcomplex) * fft_len_max * ws_len_max * zs_len_max; // Maximum does not exceed batch_size_max
        // printf("batch_size_max:%d, fft_len_max:%d, zs_len_max:%d, ws_len_max:%d, proper_batch_size: %d, array_size: %.2fMB\n",
        //        batch_size_max,
        //        fft_len_max,
        //        zs_len_max,
        //        ws_len_max,
        //        proper_batch_size,
        //        array_size * 1.0 / 1024 / 1024);
        /* Three result slots are allocated on both host and device. */
        int search_num_base = proper_batch_size;
        long long single_search_size = (long long)sizeof(SearchValue) * fft_len_max * ws_len_max * zs_len_max;
        int search_num_array = 1;
        search_results_size = (long long)search_num_array * (long long)search_num_base * single_search_size;
        long long uncapped_search_results_size = search_results_size;
        search_results_size = full_result_buffer
            ? (long long)sizeof(SearchValue) * obs.numharmstages *
                  proper_batch_size * fundamental_size
            : accel_cap_search_results_size_lib(search_results_size,
                  replay_grouped_hits ? 8 : (use_param_tiling ? 1024 : 512));
        if (search_results_size != uncapped_search_results_size)
            fprintf(stderr,
                    "[accel_wtile] capped result slot %.2f MiB -> %.2f MiB\n",
                    (double)uncapped_search_results_size / 1048576.0,
                    (double)search_results_size / 1048576.0);
        max_searchnum = (int)(search_results_size / sizeof(SearchValue));
        search_results = search_results_base;
        size_t subharmonics_bytes = (size_t)single_loop * (size_t)proper_batch_size *
                                    sizeof(SubharmonicMap);
        size_t fundamentals_host_bytes = (size_t)proper_batch_size *
                                         sizeof(ffdotpows_cu);
        size_t subharmonics_desc_host_bytes = (size_t)single_loop *
                                              (size_t)proper_batch_size *
                                              sizeof(ffdotpows_cu);
        chunk_host_bytes = (size_t)max_searchnum * sizeof(SearchValue);
#if ACCEL_STAGE_GROUPED_CUFFT
        /* grouped_stage_task_capacity already set */
        if (grouped_stage_task_capacity > ACCEL_STAGE_GROUPED_MAX_TASKS)
        {
            fprintf(stderr, "Too many grouped cuFFT stage tasks requested\n");
            exit(EXIT_FAILURE);
        }
        if (grouped_cufft_enabled)
        {
            long long early_pdata_elems = 0, early_tmpdat_elems = 0;
            for (stage = 1; stage < obs.numharmstages; stage++)
            {
                long long stage_pdata_elems = 0;
                long long stage_tmpdat_elems = 0;

                harmtosum = 1 << stage;
                for (harm = 1; harm < harmtosum; harm += 2)
                {
                    MapKey key = {harmtosum, harm};
                    MapEntry *map_entry = getMap(map, map_size, key);
                    subharminfo *shi = subharminfo_for_map_key(
                        subharminfs, map_entry->key);
                    stage_pdata_elems +=
                        (long long)proper_batch_size *
                        (long long)shi->kern[0][0].fftlen;
                    stage_tmpdat_elems +=
                        (long long)proper_batch_size *
                        (long long)shi->kern[0][0].fftlen *
                        (long long)shi->numkern_wdim *
                        (long long)shi->numkern_zdim;
                }
                if (stage <= early_last_stage)
                {
                    early_pdata_elems += stage_pdata_elems;
                    early_tmpdat_elems += stage_tmpdat_elems;
                }
                grouped_pdata_elems_max =
                    MAX(grouped_pdata_elems_max, stage_pdata_elems);
                grouped_tmpdat_elems_max =
                    MAX(grouped_tmpdat_elems_max, stage_tmpdat_elems);
            }

            /* The early harmonic stages may share a pass only if their
             * actual rounded FFT lengths and z rows fit the existing buffers.
             * Search every intermediate threshold in the original order.
             * Overflow replay retains the original SearchValue index space. */
            grouped_early_pass = grouped_prepare_enabled && replay_grouped_hits &&
                early_last_stage >= 2 &&
                grouped_stage_task_capacity >= (1 << early_last_stage) - 1 &&
                early_pdata_elems <= grouped_pdata_elems_max &&
                early_tmpdat_elems <= grouped_tmpdat_elems_max &&
                accel_env_int_lib("ACCEL_Z200_EARLY_PASS", 1, 0, 1);
            if (grouped_prepare_enabled)
            {
                int bt = accel_env_int_lib("ACCEL_Z200_PRE_BT",
                    ACCEL_GROUPED_PRE_BT, 2, 8);
                if (bt == 2 || bt == 4 || bt == 8)
                    grouped_pre_bt = bt;
                if (getenv("ACCEL_TIMING_DEBUG"))
                    fprintf(stderr, "[accel_z200] early_pass=%d pre_bt=%d early_tmp=%lld peak_tmp=%lld early_pdata=%lld peak_pdata=%lld\n",
                            grouped_early_pass, grouped_pre_bt, early_tmpdat_elems,
                            grouped_tmpdat_elems_max, early_pdata_elems,
                            grouped_pdata_elems_max);
            }
        }
        grouped_task_bytes =
            (size_t)grouped_stage_task_capacity * sizeof(AccelFftAccumulateTask);
        grouped_pdata_bytes =
            (size_t)grouped_pdata_elems_max * sizeof(fcomplex);
        grouped_tmpdat_bytes =
            (size_t)grouped_tmpdat_elems_max * sizeof(fcomplex);
        if (!grouped_cufft_enabled)
        {
            grouped_task_bytes = 0;
            grouped_pdata_bytes = 0;
            grouped_tmpdat_bytes = 0;
            fprintf(stderr,
                    "[accel_wmax] using sequential stage accumulation to bound GPU memory\n");
        }
#if ACCEL_STAGE_ACCUMULATOR
        /* Fundamental and grouped inverse FFTs use the same stream, in sequence. */
        array_size = MAX(array_size, (long long)grouped_tmpdat_bytes);
#endif
#endif

        if (persistent_runtime)
        {
            ensure_runtime_device_buffer((void **)&runtime->full_tmpdat_array,
                                         &runtime->full_tmpdat_bytes,
                                         (size_t)array_size);
#if ACCEL_STAGE_GROUPED_CUFFT
            if (grouped_cufft_enabled)
            {
                ensure_runtime_device_buffer((void **)&runtime->grouped_pdata_array,
                                             &runtime->grouped_pdata_bytes,
                                             grouped_pdata_bytes);
                ensure_runtime_device_buffer((void **)&runtime->grouped_tasks_dev,
                                             &runtime->grouped_tasks_dev_bytes,
                                             grouped_task_bytes);
            }
#endif
            ensure_runtime_device_buffer((void **)&runtime->subharmonics_add,
                                         &runtime->subharmonics_add_bytes,
                                         subharmonics_bytes);
            ensure_runtime_device_buffer((void **)&runtime->subharmonics_desc_dev,
                                         &runtime->subharmonics_desc_dev_bytes,
                                         subharmonics_desc_host_bytes);
            ensure_runtime_host_buffer((void **)&runtime->subharmonics_add_host,
                                       &runtime->subharmonics_add_host_bytes,
                                       subharmonics_bytes);
            ensure_runtime_plain_buffer((void **)&runtime->fundamentals_host,
                                        &runtime->fundamentals_host_bytes,
                                        fundamentals_host_bytes);
            ensure_runtime_plain_buffer((void **)&runtime->subharmonics_desc_host,
                                        &runtime->subharmonics_desc_host_bytes,
                                        subharmonics_desc_host_bytes);

            full_tmpdat_array = runtime->full_tmpdat_array;
#if ACCEL_STAGE_GROUPED_CUFFT
            grouped_pdata_array = runtime->grouped_pdata_array;
            grouped_tasks_dev = runtime->grouped_tasks_dev;
#endif
            subharmonics_add = runtime->subharmonics_add;
            subharmonics_desc_dev = runtime->subharmonics_desc_dev;
            subharmonics_add_host = runtime->subharmonics_add_host;
            fundamentals_host = runtime->fundamentals_host;
            subharmonics_desc_host = runtime->subharmonics_desc_host;
        }
        else
        {
            CUDA_CHECK(cudaMallocAsync((void **)&full_tmpdat_array, array_size, main_stream));
#if ACCEL_STAGE_GROUPED_CUFFT
            if (grouped_cufft_enabled)
            {
                CUDA_CHECK(cudaMallocAsync((void **)&grouped_pdata_array,
                                           grouped_pdata_bytes, main_stream));
                CUDA_CHECK(cudaMallocAsync((void **)&grouped_tasks_dev,
                                           grouped_task_bytes, main_stream));
            }
#endif
            CUDA_CHECK(cudaMallocAsync((void **)&subharmonics_add, subharmonics_bytes,
                                       main_stream));
            CUDA_CHECK(cudaMallocAsync((void **)&subharmonics_desc_dev,
                                       subharmonics_desc_host_bytes,
                                       main_stream));
            CUDA_CHECK(cudaHostAlloc((void **)&subharmonics_add_host,
                                     subharmonics_bytes,
                                     cudaHostAllocDefault));
            fundamentals_host = (ffdotpows_cu *)malloc(fundamentals_host_bytes);
            subharmonics_desc_host = (ffdotpows_cu *)malloc(subharmonics_desc_host_bytes);
            if (fundamentals_host == NULL || subharmonics_desc_host == NULL)
            {
                fprintf(stderr, "Failed to allocate accelsearch host descriptor buffers\n");
                exit(EXIT_FAILURE);
            }
        }
        init_result_slots(&result_slots, &result_slot_count,
                          (size_t)search_results_size, chunk_host_bytes,
                          subharmonics_desc_host_bytes,
#if ACCEL_STAGE_GROUPED_CUFFT
                          grouped_task_bytes * (size_t)obs.numharmstages,
                          0,
#else
                          0, 0,
#endif
                          persistent_runtime
        );

        }

        /* Reset indices if needed and search for real */
        if (obs.numharmstages > 1)
        { /* Search the subharmonics */
            int batch_size = map[0].value.count;
            long long single_batch_size = obs.numharmstages * proper_batch_size * fundamental_size;
            int current_batch = -1;
            long long *fundamental_rlos = (long long *)malloc(batch_size * sizeof(long long));
            int result_head = 0;
            int result_tail = 0;
            int result_inflight = 0;
            int gpu_failed = 0;
            int batch_timing = accel_batch_timing_enabled_lib();
            AccelSearchDrainCtx drain_ctx;

            memset(&drain_ctx, 0, sizeof(drain_ctx));
            drain_ctx.fundamental_numrs = fundamental_numrs;
            drain_ctx.fundamental_numzs = fundamental_numzs;
            drain_ctx.fundamental_numws = fundamental_numws;
            drain_ctx.fundamental_zlo = fundamental_zlo;
            drain_ctx.fundamental_wlo = fundamental_wlo;
            drain_ctx.proper_batch_size = proper_batch_size;
            drain_ctx.numharmstages = obs.numharmstages;
            drain_ctx.max_searchnum = max_searchnum;
            drain_ctx.fundamental_size = fundamental_size;
            drain_ctx.single_batch_size = single_batch_size;
            drain_ctx.fundamental_rlos = fundamental_rlos;
            drain_ctx.fundamental_rlos_count = (size_t)batch_size;
            drain_ctx.numindeps_host = numindeps_host;
            /* Counts for later slots may already be queued on drain_stream.
             * Once this slot is ready, use the idle sub_stream for its results. */
            drain_ctx.copy_stream = replay_grouped_hits ? sub_stream : drain_stream;
            drain_ctx.chunk_result_bytes = &chunk_result_bytes;

            int pipe_idx = 0;
            int j = 0;
            long long replay_first = 0;
            long long replay_size = 0;
            long long replay_end = 0;

            while ((j < batch_size || result_inflight > 0) && !gpu_failed)
            {
                if (result_inflight > 0)
                {
                    AccelSearchResultSlot *head = &result_slots[result_head];
                    int wait = j == batch_size || result_inflight == result_slot_count ||
                               replay_size != 0;
                    int drain_status = drain_result_slot(head, &drain_ctx, &cands, wait);
                    if (drain_status < 0)
                    {
                        CUDA_CHECK(cudaStreamSynchronize(main_stream));
                        CUDA_CHECK(cudaStreamSynchronize(sub_stream));
                        if (replay_grouped_hits)
                        {
                            /* The failed batch has not been merged. Discard later queued
                             * batches and submit them again after this one, in order. */
                            CUDA_CHECK(cudaStreamSynchronize(drain_stream));
                            j = head->batch_start;
                            if (replay_size == 0)
                            {
                                replay_first = (long long)head->current_batch * single_batch_size;
                                replay_size = (long long)head->current_batch_size *
                                              obs.numharmstages * fundamental_size;
                                replay_end = replay_first + replay_size;
                                fprintf(stderr, "[accel_overflow] replaying batch %d in index order\n",
                                        head->current_batch);
                            }
                            /* Each search cell emits at most once, so halving reaches
                             * a range that fits even the smallest permitted slot. */
                            replay_size = (MIN(replay_size, replay_end - replay_first) + 1) / 2;
                            for (int i = 0; i < result_slot_count; i++)
                                result_slots[i].in_use = 0;
                            result_inflight = result_head = result_tail = 0;
                            continue;
                        }
                        ensure_fallback_result_buffers(
                            runtime, persistent_runtime, main_stream,
                            (size_t)search_results_size, chunk_host_bytes,
                            &search_results_base, &search_results,
                            &search_nums, &search_nums_host,
                            &d_too_large, &too_large, &chunk_host);
                        if (rerun_search_batch_sync(
                                obs_ptr, &obs, subharminfs, map, map_size,
                                result_slots[result_head].batch_start,
                                result_slots[result_head].current_batch,
                                result_slots[result_head].current_batch_size,
                                proper_batch_size, single_loop,
                                fundamental_numrs, fundamental_numzs,
                                fundamental_numws, fundamental_zlo,
                                fundamental_wlo, fundamental_size,
                                single_batch_size, fundamental_rlos,
                                numindeps_host, offset_array, fkern_gpu,
                                full_tmpdat_array, subharmonics_add,
                                subharmonics_add_host, fundamentals_host,
                                subharmonics_desc_host, search_results,
                                search_nums, search_nums_host, d_too_large,
                                too_large, chunk_host, max_searchnum,
                                main_stream, &cands, &chunk_iterations,
                                &chunk_result_bytes))
                        {
                            gpu_status = 1;
                            gpu_failed = 1;
                        }
                        head->in_use = 0;
                    }
                    if (drain_status != 0)
                    {
                        result_head = (result_head + 1) % result_slot_count;
                        result_inflight--;
                        if (replay_size != 0)
                        {
                            replay_first += MIN(replay_size, replay_end - replay_first);
                            if (replay_first < replay_end)
                            {
                                j = head->batch_start;
                                if (head->h_count[0] < (unsigned int)max_searchnum / 4)
                                    replay_size = MIN(replay_size * 2, replay_end - replay_first);
                            }
                            else
                            {
                                set_accel_hit_window(NULL, 0, 0);
                                replay_size = 0;
                            }
                        }
                        continue;
                    }
                }

                AccelSearchResultSlot *slot;
                current_batch = j / proper_batch_size;
                int current_batch_size = MIN(proper_batch_size, batch_size - j);
                ffdotpows_cu *fundamentals = fundamentals_host;
                double *startr_array = map[0].value.startr_array;
                double *lastr_array = map[0].value.lastr_array;
                set_powers_pipe_offset(pipe_idx * single_loop);

                /* ---- Phase 1: Submit GPU work into the stream ---- */
                slot = &result_slots[result_tail];
                if (replay_size != 0)
                    set_accel_hit_window(slot->d_count, replay_first,
                                         replay_first + MIN(replay_size, replay_end - replay_first));
                slot->timing_enabled = batch_timing;
                slot->timing_stage_count = obs.numharmstages;
#if ACCEL_STAGE_GROUPED_CUFFT
                slot->timing_grouped_cufft = grouped_cufft_enabled;
#else
                slot->timing_grouped_cufft = 0;
#endif
                if (batch_timing)
                    CUDA_CHECK(cudaEventRecord(slot->timing_batch_start,
                                               main_stream));

                subharm_fderivs_vol_cu_batch(
                    fundamentals, 1, 1, startr_array + j,
                    lastr_array + j, &subharminfs[0][0], obs_ptr,
                    main_stream, full_tmpdat_array, full_tmpdat_array,
                    current_batch_size, fkern_gpu, 0, j);
                if (batch_timing)
                    CUDA_CHECK(cudaEventRecord(slot->timing_fundamental_done,
                                               main_stream));

                for (int ib = 0; ib < current_batch_size; ib++)
                {
                    fundamental_rlos[j + ib] = fundamentals[ib].rlo;
                }

#if ACCEL_STAGE_ACCUMULATOR
	                    slot->batch_start = j;
	                    slot->current_batch = current_batch;
	                    slot->current_batch_size = current_batch_size;
	                    slot->h_count[0] = 0;
	                    slot->h_too_large[0] = 0;
	
	                    accel_nvtx_push("staged_accumulator_search_chunks");
	                    chunk_iterations++;
	                    CUDA_CHECK(cudaMemsetAsync(slot->d_count, 0,
	                                               sizeof(unsigned long long int),
	                                               main_stream));
	                    CUDA_CHECK(cudaMemsetAsync(slot->d_too_large, 0, sizeof(int),
	                                               main_stream));
	
	                    accel_nvtx_push("search_stage_0");
	                    search_accumulated_stage(
	                        fundamentals, 0, obs.numharmstages,
	                        current_batch_size, main_stream, slot->d_results,
	                        slot->d_count,
	                        (long long)(current_batch * single_batch_size),
	                        proper_batch_size, max_searchnum,
	                        slot->d_too_large, 0, fundamental_numrs);
	                    if (batch_timing)
	                        CUDA_CHECK(cudaEventRecord(
	                            slot->timing_stage_search_done[0],
	                            main_stream));
	                    accel_nvtx_pop();
	
	                    int kk = 0;
#if ACCEL_STAGE_GROUPED_CUFFT
                        AccelFftAccumulateTask *grouped_tasks_host = NULL;
                        int stage_task_count = 0;
                        long long stage_pdata_elems = 0;
                        int pass_first_stage = 1;
#endif
	                    for (stage = 1; stage < obs.numharmstages; stage++)
	                    {
	                        harmtosum = 1 << stage;
	                        if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
	                            CUDA_CHECK(cudaEventRecord(
	                                slot->timing_stage_accum_start[stage],
	                                main_stream));
#if ACCEL_STAGE_GROUPED_CUFFT
                            /* Append tasks in harmonic-stage order without
                             * exceeding the final stage's capacity. */
                            if (!grouped_early_pass || stage == 1 || stage > early_last_stage)
                            {
                                pass_first_stage = stage;
                                stage_task_count = 0;
                                stage_pdata_elems = 0;
                                if (grouped_cufft_enabled)
                                    grouped_tasks_host = slot->h_grouped_tasks +
                                        (size_t)stage * grouped_stage_task_capacity;
                            }
#endif
	                        for (harm = 1; harm < harmtosum; harm += 2)
	                        {
	                            MapKey k = {harmtosum, harm};
	                            MapEntry *map_entry = getMap(map, map_size, k);
	                            if (map_entry == NULL)
	                            {
	                                fprintf(stderr, "map_entry should not be null\n");
	                                exit(EXIT_FAILURE);
	                            }
	
	                            ffdotpows_cu *subharmonics_batch =
	                                slot->h_subharmonics_desc +
	                                ((size_t)kk * (size_t)proper_batch_size);
	                            subharminfo *shi_local =
	                                subharminfo_for_map_key(subharminfs,
	                                                        map_entry->key);
	                            double *sub_startr_array =
	                                map_entry[0].value.startr_array + j;
	                            double *sub_lastr_array =
	                                map_entry[0].value.lastr_array + j;
	                            int harmtosum_local = map_entry[0].key.harmtosum;
	                            int harm_local = map_entry[0].key.harm;
#if ACCEL_STAGE_GROUPED_CUFFT
		                            if (grouped_cufft_enabled)
		                            {
		                                if (stage_task_count >=
		                                    grouped_stage_task_capacity)
		                                {
		                                    fprintf(stderr, "Too many grouped cuFFT stage tasks\n");
		                                    exit(EXIT_FAILURE);
		                                }
		                                int fftlen_local = shi_local->kern[0][0].fftlen;
		                                long long pdata_offset = stage_pdata_elems;
		                                stage_pdata_elems +=
		                                    (long long)current_batch_size *
		                                    (long long)fftlen_local;
		                                if ((size_t)stage_pdata_elems * sizeof(fcomplex) >
		                                    grouped_pdata_bytes)
		                                {
		                                    fprintf(stderr, "Grouped cuFFT pdata buffer is too small\n");
		                                    exit(EXIT_FAILURE);
		                                }
		                                AccelFftAccumulateTask *group_task =
		                                    &grouped_tasks_host[stage_task_count];
		                                subharm_fderivs_vol_cu_batch_accumulate_prepare_ex(
		                                    subharmonics_batch, fundamentals,
		                                    harmtosum_local, harm_local,
		                                    sub_startr_array, sub_lastr_array,
		                                    shi_local, obs_ptr, main_stream,
		                                    full_tmpdat_array, full_tmpdat_array,
		                                    current_batch_size,
		                                    fkern_gpu + offset_array[stage][harm - 1],
		                                    kk, j, grouped_pdata_array + pdata_offset,
		                                    group_task, grouped_prepare_enabled);
		                                stage_task_count++;
		                            }
		                            else
		                            {
		                                subharm_fderivs_vol_cu_batch_accumulate(
		                                    subharmonics_batch, fundamentals,
		                                    harmtosum_local, harm_local,
		                                    sub_startr_array, sub_lastr_array,
		                                    shi_local, obs_ptr, main_stream,
		                                    full_tmpdat_array, full_tmpdat_array,
		                                    current_batch_size,
		                                    fkern_gpu + offset_array[stage][harm - 1],
		                                    kk, j);
		                            }
#else
	                            subharm_fderivs_vol_cu_batch_accumulate(
	                                subharmonics_batch, fundamentals,
	                                harmtosum_local, harm_local,
	                                sub_startr_array, sub_lastr_array,
	                                shi_local, obs_ptr, main_stream,
	                                full_tmpdat_array, full_tmpdat_array,
	                                current_batch_size,
	                                fkern_gpu + offset_array[stage][harm - 1],
	                                kk, j);
#endif
	                            kk++;
	                        }
#if ACCEL_STAGE_GROUPED_CUFFT
                            if (grouped_cufft_enabled)
                            {
                                if (grouped_early_pass && stage < early_last_stage)
                                {
                                    /* No GPU work has been submitted yet for
                                     * these descriptors. Attribute the fused
                                     * pass to its final stage in batch timing output. */
                                    if (batch_timing)
                                    {
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_prepare_done[stage], main_stream));
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_task_h2d_done[stage], main_stream));
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_pre_done[stage], main_stream));
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_cufft_done[stage], main_stream));
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_after_done[stage], main_stream));
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_accum_done[stage], main_stream));
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_search_done[stage], main_stream));
                                    }
                                    continue;
                                }

                                AccelGroupedLayout *layout = prepare_grouped_layout(
                                    stage, current_batch_size != proper_batch_size,
                                    grouped_tasks_host, stage_task_count,
                                    grouped_tmpdat_bytes, main_stream, grouped_pre_bt);
                                if (!grouped_prepare_enabled && batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
                                    CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_prepare_done[stage], main_stream));
                                CUDA_CHECK(cudaMemcpyAsync(
                                    grouped_tasks_dev, grouped_tasks_host,
                                    (size_t)stage_task_count * sizeof(AccelFftAccumulateTask),
                                    cudaMemcpyHostToDevice, main_stream));
                                if (grouped_prepare_enabled)
                                {
                                    /* The radix/median and rinds arithmetic keeps
                                     * each task's own harmonic fraction. All
                                     * prepared rows remain live until the pass. */
                                    int first_task = 0;
                                    for (int ps = pass_first_stage; ps <= stage; ps++)
                                    {
                                        int count = 1 << (ps - 1);
                                        accel_prepare_grouped_stage(grouped_tasks_host + first_task,
                                            grouped_tasks_dev + first_task, count, ps, j,
                                            obs_ptr, main_stream);
                                        first_task += count;
                                    }
                                    if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
                                        CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_prepare_done[stage], main_stream));
                                }
                                if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
                                    CUDA_CHECK(cudaEventRecord(slot->timing_stage_group_task_h2d_done[stage], main_stream));
                                /* The grouped metadata casts the starting r to float.
                                 * On this integral, exactly representable grid, its low
                                 * eight quarter-bin bits determine every dyadic map. */
                                int rind_phase = -1;
                                if (grouped_prepare_enabled && ACCEL_RDR == 4 &&
                                    ACCEL_DR == 0.25 && obs.rlo >= 0.0 &&
                                    obs.rlo == floor(obs.rlo) && obs.corr_uselen % 4 == 0 &&
                                    (double)obs.highestbin + rstep <= 16777216.0)
                                    rind_phase = (int)(((long long)obs.rlo * 4 +
                                        (long long)j * obs.corr_uselen) & 255);
                                do_fft_grouped_accumulate_pass(
                                    grouped_tasks_dev, stage_task_count,
                                    layout->tiles_dev, layout->group_count,
                                    layout->group_fftlen, layout->group_tmp_base_elems,
                                    layout->group_total_ffts, layout->group_tile_start,
                                    layout->group_tile_count,
                                    current_batch_size, fundamentals, full_tmpdat_array,
                                    main_stream,
                                    batch_timing && stage < ACCEL_TIMING_MAX_STAGES ?
                                        slot->timing_stage_group_pre_done[stage] : NULL,
                                    batch_timing && stage < ACCEL_TIMING_MAX_STAGES ?
                                        slot->timing_stage_group_cufft_done[stage] : NULL,
                                    batch_timing && stage < ACCEL_TIMING_MAX_STAGES ?
                                        slot->timing_stage_group_after_done[stage] : NULL,
                                    stage, obs.numharmstages, slot->d_results,
                                    slot->d_count, (long long)(current_batch * single_batch_size),
                                    max_searchnum, slot->d_too_large,
                                    pass_first_stage, grouped_pre_bt, grouped_tasks_host, rind_phase);
                            }
#endif
	                        if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
	                            CUDA_CHECK(cudaEventRecord(
	                                slot->timing_stage_accum_done[stage],
	                                main_stream));

#if ACCEL_STAGE_GROUPED_CUFFT
		                        if (grouped_cufft_enabled)
		                        {
		                            if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
		                                CUDA_CHECK(cudaEventRecord(
		                                    slot->timing_stage_search_done[stage],
		                                    main_stream));
		                        }
		                        else
		                        {
		                            search_accumulated_stage(
		                                fundamentals, stage, obs.numharmstages,
		                                current_batch_size, main_stream,
		                                slot->d_results, slot->d_count,
		                                (long long)(current_batch * single_batch_size),
		                                proper_batch_size, max_searchnum,
		                                slot->d_too_large, 0, fundamental_numrs);
		                            if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
		                                CUDA_CHECK(cudaEventRecord(
		                                    slot->timing_stage_search_done[stage],
		                                    main_stream));
		                        }
#else
	                        accel_nvtx_push("search_accumulated_stage");
	                        search_accumulated_stage(
	                            fundamentals, stage, obs.numharmstages,
	                            current_batch_size, main_stream, slot->d_results,
	                            slot->d_count,
	                            (long long)(current_batch * single_batch_size),
	                            proper_batch_size, max_searchnum,
	                            slot->d_too_large, 0, fundamental_numrs);
	                        if (batch_timing && stage < ACCEL_TIMING_MAX_STAGES)
	                            CUDA_CHECK(cudaEventRecord(
	                                slot->timing_stage_search_done[stage],
	                                main_stream));
	                        accel_nvtx_pop();
#endif
	                    }
	                    CUDA_CHECK(cudaEventRecord(slot->gpu_done_event,
	                                               main_stream));
	                    CUDA_CHECK(cudaStreamWaitEvent(drain_stream,
	                                                   slot->gpu_done_event, 0));
	                    CUDA_CHECK(cudaMemcpyAsync(slot->h_too_large,
	                                               slot->d_too_large, sizeof(int),
	                                               cudaMemcpyDeviceToHost,
	                                               drain_stream));
	                    CUDA_CHECK(cudaMemcpyAsync(slot->h_count, slot->d_count,
	                                               sizeof(unsigned long long int),
	                                               cudaMemcpyDeviceToHost,
	                                               drain_stream));
	                    if (batch_timing)
	                        CUDA_CHECK(cudaEventRecord(slot->timing_ready_event,
	                                                   drain_stream));
	                    CUDA_CHECK(cudaEventRecord(slot->ready_event, drain_stream));
#else
	                    if (batch_timing)
	                        slot->timing_stage_count = 0;
	                    int kk = 0;
	                    for (stage = 1; stage < obs.numharmstages; stage++)
	                    {
	                        harmtosum = 1 << stage;
	                        for (harm = 1; harm < harmtosum; harm += 2)
	                        {
	                            // prepare batch
	                            MapKey k = {harmtosum, harm};
	                            MapEntry *map_entry = getMap(map, map_size, k);
	                            if (map_entry == NULL)
	                            {
	                                fprintf(stderr, "map_entry should not be null\n");
	                                exit(EXIT_FAILURE);
	                            }
	
	                            ffdotpows_cu *subharmonics_batch =
	                                slot->h_subharmonics_desc +
	                                ((size_t)kk * (size_t)proper_batch_size);
		                            subharminfo *shi_local =
		                                subharminfo_for_map_key(subharminfs,
		                                                        map_entry->key);
	
	                            double *sub_startr_array = map_entry[0].value.startr_array + j;
	                            double *sub_lastr_array = map_entry[0].value.lastr_array + j;
	                            int harmtosum_local = map_entry[0].key.harmtosum;
	                            int harm_local = map_entry[0].key.harm;
	
	                            subharm_fderivs_vol_cu_batch(
	                                subharmonics_batch, harmtosum_local,
	                                harm_local, sub_startr_array,
	                                sub_lastr_array, shi_local, obs_ptr,
	                                main_stream, full_tmpdat_array,
	                                full_tmpdat_array, current_batch_size,
	                                fkern_gpu + offset_array[stage][harm - 1],
	                                kk, j);
	
	                            CUDA_CHECK(cudaMemcpyAsync(
	                                subharmonics_desc_dev +
	                                    ((size_t)kk * (size_t)proper_batch_size),
	                                subharmonics_batch,
	                                (size_t)current_batch_size * sizeof(ffdotpows_cu),
	                                cudaMemcpyHostToDevice,
	                                main_stream));
	                            pack_subharmonic_maps_from_desc(
	                                subharmonics_desc_dev +
	                                    ((size_t)kk * (size_t)proper_batch_size),
	                                subharmonics_add +
	                                    ((size_t)kk * (size_t)current_batch_size),
	                                current_batch_size, kk, main_stream);
	                            kk++;
	                        }
	                        if (gpu_failed)
	                            break;
	                    }
	                    if (gpu_failed)
	                        break;
	
	                    slot->batch_start = j;
	                    slot->current_batch = current_batch;
	                    slot->current_batch_size = current_batch_size;
	                    slot->h_count[0] = 0;
	                    slot->h_too_large[0] = 0;
	
	                    accel_nvtx_push("fuse_search_chunks");
	                    chunk_iterations++;
	
	                    /* ---- Dual-stream fuse: signal sub_stream ---- */
	                    CUDA_CHECK(cudaEventRecord(subharm_done_event, main_stream));
	                    CUDA_CHECK(cudaStreamWaitEvent(sub_stream, subharm_done_event, 0));
	
	                    CUDA_CHECK(cudaMemsetAsync(slot->d_count, 0,
	                                               sizeof(unsigned long long int),
	                                               sub_stream));
	                    CUDA_CHECK(cudaMemsetAsync(slot->d_too_large, 0, sizeof(int),
	                                               sub_stream));
	                    accel_nvtx_push("fuse_search");
	                    fuse_add_search_batch(fundamentals, subharmonics_add,
	                                          (obs.numharmstages - 1),
	                                          current_batch_size, sub_stream,
	                                          slot->d_results, slot->d_count,
	                                          (long long)(current_batch * single_batch_size),
	                                          proper_batch_size, max_searchnum,
	                                          slot->d_too_large, 0,
	                                          fundamental_numrs);
	                    accel_nvtx_pop();
	                    CUDA_CHECK(cudaMemcpyAsync(slot->h_too_large,
	                                               slot->d_too_large, sizeof(int),
	                                               cudaMemcpyDeviceToHost,
	                                               sub_stream));
	                    CUDA_CHECK(cudaMemcpyAsync(slot->h_count, slot->d_count,
	                                               sizeof(unsigned long long int),
	                                               cudaMemcpyDeviceToHost,
	                                               sub_stream));
	                    if (batch_timing)
	                        CUDA_CHECK(cudaEventRecord(slot->timing_ready_event,
	                                                   sub_stream));
	                    CUDA_CHECK(cudaEventRecord(slot->ready_event, sub_stream));
#endif
                    slot->in_use = 1;
                    result_tail = (result_tail + 1) % result_slot_count;
                    result_inflight++;
                    accel_nvtx_pop();

                    /* Flip pipe index for next chunk */
                    pipe_idx = 1 - pipe_idx;

                    /* ---- Phase 2: Free batch GPU memory (async) ---- */
                    free_ffdotpows_cu_batch(fundamentals, current_batch_size, main_stream);

                    j += current_batch_size;
            }
            cudaStreamSynchronize(main_stream);
            cudaStreamSynchronize(sub_stream);
#if ACCEL_STAGE_GROUPED_CUFFT
            /* CPU2 uses the host FFT on this path. Do not enqueue a cudaFree
             * from a CPU2 worker while the next DM is running on the GPU.
             * All coarse-search and replay readers have completed here. */
            if (grouped_prepare_enabled && cmd && !cmd->gpu_refine && obs_ptr->fft_gpu)
            {
                CUDA_CHECK(cudaFreeAsync(obs_ptr->fft_gpu, main_stream));
                obs_ptr->fft_gpu = NULL;
            }
#endif
            free(fundamental_rlos);
        }
            if (use_param_tiling)
            {
                cudaFree(active_fkern_gpu);
                free_offset_array_host(active_offset_array, obs.numharmstages);
                if (lazy_tiling)
                    free_subharminfos_cu(&obs, active_subharminfs);
                else
                    free_wtile_subharminfos(active_subharminfs,
                                            obs.numharmstages);
            }
            }
        }
        }

        CUDA_CHECK(cudaEventDestroy(subharm_done_event));
        if (result_slots != NULL && !persistent_runtime)
        {
            free_result_slots(result_slots, result_slot_count);
            result_slots = NULL;
            result_slot_count = 0;
        }

        if (!persistent_runtime)
        {
            if (full_tmpdat_array)
                cudaFreeAsync(full_tmpdat_array, main_stream);
#if ACCEL_STAGE_GROUPED_CUFFT
            if (grouped_pdata_array)
                cudaFreeAsync(grouped_pdata_array, main_stream);
            if (grouped_tasks_dev)
                cudaFreeAsync(grouped_tasks_dev, main_stream);
#endif
            if (search_results)
                cudaFreeAsync(search_results, main_stream);
            if (subharmonics_add)
                cudaFreeAsync(subharmonics_add, main_stream);
            if (subharmonics_desc_dev)
                cudaFreeAsync(subharmonics_desc_dev, main_stream);
            if (search_nums)
                cudaFreeAsync(search_nums, main_stream);
            if (d_too_large)
                cudaFreeAsync(d_too_large, main_stream);
            // clean cufftPlan
#if ACCEL_STAGE_GROUPED_CUFFT
            free_grouped_layouts();
#endif
            clear_cache();
            if (!use_param_tiling)
            {
                cudaFree(fkern_gpu);
                free_offset_array_host(offset_array, obs.numharmstages);
            }
            // Synchronize streams before destroying to ensure all async operations complete
            cudaStreamSynchronize(main_stream);
            cudaStreamSynchronize(sub_stream);
            cudaStreamSynchronize(drain_stream);
            if (!use_param_tiling)
            {
                CUDA_CHECK(cudaStreamDestroy(main_stream));
                CUDA_CHECK(cudaStreamDestroy(sub_stream));
                CUDA_CHECK(cudaStreamDestroy(drain_stream));
            }

            if (subharmonics_add_host)
                CUDA_CHECK(cudaFreeHost(subharmonics_add_host));
            if (fundamentals_host)
                free(fundamentals_host);
            if (subharmonics_desc_host)
                free(subharmonics_desc_host);
            if (too_large)
                CUDA_CHECK(cudaFreeHost(too_large));
            if (search_nums_host)
                CUDA_CHECK(cudaFreeHost(search_nums_host));
            if (chunk_host)
                CUDA_CHECK(cudaFreeHost(chunk_host));
        }
        if (use_param_tiling)
        {
            cudaStreamSynchronize(main_stream);
            cudaStreamSynchronize(sub_stream);
            cudaStreamSynchronize(drain_stream);
            CUDA_CHECK(cudaStreamDestroy(main_stream));
            CUDA_CHECK(cudaStreamDestroy(sub_stream));
            CUDA_CHECK(cudaStreamDestroy(drain_stream));
        }

        freeMap(map, &max_map_size);
        free(subw_host);
        free(powcuts_host);
        free(numharms_host);
        free(numindeps_host);
    }
    // Free the inds_array pointer array (GPU memory already freed in free_subharmonic_cu_batch)
    if (!persistent_runtime)
        free_inds_array();
    if (!requested_persistent_runtime && subharminfs != NULL)
    {
        free_subharminfos(&obs, subharminfs);
    }
    if (!(cmd != NULL && cmd->keep_subharminfs))
        subharminfs = NULL;
    *cands_ptr = cands;
#if ACCEL_STAGE_GROUPED_CUFFT
    if (accel_batch_timing_enabled_lib())
        fprintf(stderr, "[accel_grouped_layout] builds=%llu reuses=%llu\n",
                g_grouped_layout_builds - layout_builds_before,
                g_grouped_layout_reuses - layout_reuses_before);
#endif
    return gpu_status;
}

int accelsearch_GPU(accelobs *obs_ptr, subharminfo **subharminfs,
                    GSList **cands_ptr, Cmdline *cmd)
{
    return accelsearch_GPU_impl(obs_ptr, subharminfs, cands_ptr, cmd, 0);
}

static void validate_cpu2_candidate(const accelcand *cand, int cand_index,
                                    int numcands, const accelobs *obs)
{
    const char *accelnm = (obs != NULL && obs->accelnm != NULL) ?
        obs->accelnm : "<unknown>";
    const char *candnm = (obs != NULL && obs->candnm != NULL) ?
        obs->candnm : "<unknown>";

    if (cand == NULL)
    {
        fprintf(stderr,
                "Invalid CPU2 candidate after optimization: accelnm='%s' candnm='%s' cand_index=%d numcands=%d cand=NULL\n",
                accelnm, candnm, cand_index, numcands);
        exit(EXIT_FAILURE);
    }
    if (cand->numharm <= 0 || cand->derivs == NULL ||
        cand->pows == NULL || cand->hirs == NULL ||
        cand->hizs == NULL || cand->hiws == NULL)
    {
        fprintf(stderr,
                "Invalid CPU2 candidate after optimization: accelnm='%s' candnm='%s' cand_index=%d numcands=%d numharm=%d r=%.17g z=%.17g w=%.17g derivs=%p pows=%p hirs=%p hizs=%p hiws=%p\n",
                accelnm, candnm, cand_index, numcands, cand->numharm,
                cand->r, cand->z, cand->w, (void *)cand->derivs,
                (void *)cand->pows, (void *)cand->hirs,
                (void *)cand->hizs, (void *)cand->hiws);
        exit(EXIT_FAILURE);
    }
}

static int accel_many_stage_accum_enabled_lib(void)
{
    return 1;
}

static int accel_many_mem_debug_enabled_lib(void)
{
    return 0;
}

static int accel_many_result_slots_lib(void)
{
    return 3;
}

static double accel_bytes_to_mib(double bytes)
{
    return bytes / (1024.0 * 1024.0);
}

static int choose_auto_batch_size_many_lib(
    int requested_batch_size, int batch_size_max, int file_count,
    long long tmpdat_elems_max, long long result_plane_elems,
    long long fundamental_powers_elems, long long all_powers_elems,
    int subharm_count, int corr_uselen, size_t input_fft_cache_bytes,
    int stage_accum_enabled)
{
    (void)file_count;
    (void)tmpdat_elems_max;
    (void)result_plane_elems;
    (void)fundamental_powers_elems;
    (void)all_powers_elems;
    (void)subharm_count;
    (void)corr_uselen;
    (void)input_fft_cache_bytes;
    (void)stage_accum_enabled;
    return MIN(requested_batch_size, batch_size_max);
}

static void init_many_result_slots(AccelSearchManyResultSlot **slots_out,
                                   int *num_slots_out,
                                   size_t device_results_bytes,
                                   size_t host_results_bytes,
                                   size_t counts_bytes,
                                   size_t too_large_bytes,
                                   size_t fundamental_rlos_count,
                                   size_t grouped_tasks_bytes,
                                   size_t grouped_tiles_bytes)
{
    int num_slots = accel_many_result_slots_lib();
    AccelSearchManyResultSlot *slots;

    if (g_many_result_slots != NULL)
    {
        *slots_out = g_many_result_slots;
        *num_slots_out = g_many_result_slot_count;
        return;
    }

    slots = (AccelSearchManyResultSlot *)calloc((size_t)num_slots,
                                                 sizeof(*slots));

    if (slots == NULL)
    {
        fprintf(stderr, "Failed to allocate accelsearch many result slots\n");
        exit(EXIT_FAILURE);
    }

    for (int ii = 0; ii < num_slots; ii++)
    {
        slots[ii].d_results_bytes = device_results_bytes;
        slots[ii].h_results_bytes = host_results_bytes;
        slots[ii].counts_bytes = counts_bytes;
        slots[ii].too_large_bytes = too_large_bytes;
        slots[ii].h_fundamental_rlos_count = fundamental_rlos_count;
        CUDA_CHECK(cudaMalloc((void **)&slots[ii].d_results,
                              device_results_bytes));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_results,
                                 host_results_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc((void **)&slots[ii].d_counts, counts_bytes));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_counts, counts_bytes,
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc((void **)&slots[ii].d_too_large,
                              too_large_bytes));
        CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_too_large,
                                 too_large_bytes, cudaHostAllocDefault));
        slots[ii].h_grouped_tasks_bytes = grouped_tasks_bytes;
        slots[ii].h_grouped_tiles_bytes = grouped_tiles_bytes;
        if (grouped_tasks_bytes > 0)
            CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_grouped_tasks,
                                     grouped_tasks_bytes,
                                     cudaHostAllocDefault));
        if (grouped_tiles_bytes > 0)
            CUDA_CHECK(cudaHostAlloc((void **)&slots[ii].h_grouped_tiles,
                                     grouped_tiles_bytes,
                                     cudaHostAllocDefault));
        slots[ii].h_fundamental_rlos =
            (long long *)calloc(fundamental_rlos_count, sizeof(long long));
        if (slots[ii].h_fundamental_rlos == NULL)
        {
            fprintf(stderr,
                    "Failed to allocate accelsearch many slot rlo cache\n");
            exit(EXIT_FAILURE);
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&slots[ii].ready_event,
                                            cudaEventDisableTiming));
    }

    *slots_out = slots;
    *num_slots_out = num_slots;
    g_many_result_slots = slots;
    g_many_result_slot_count = num_slots;
}

static void debug_many_stage_counts(const char *label,
                                    int current_batch,
                                    int batch_start,
                                    int stage,
                                    AccelSearchManyResultSlot *slot,
                                    int file_count,
                                    size_t counts_bytes,
                                    size_t too_large_bytes,
                                    int max_searchnum,
                                    cudaStream_t stream)
{
    (void)label;
    (void)current_batch;
    (void)batch_start;
    (void)stage;
    (void)slot;
    (void)file_count;
    (void)counts_bytes;
    (void)too_large_bytes;
    (void)max_searchnum;
    (void)stream;
}

static void free_many_result_slots(AccelSearchManyResultSlot *slots,
                                   int num_slots)
{
    if (slots == NULL)
        return;
    for (int ii = 0; ii < num_slots; ii++)
    {
        if (slots[ii].ready_event)
            CUDA_CHECK(cudaEventDestroy(slots[ii].ready_event));
        if (slots[ii].d_results)
            CUDA_CHECK(cudaFree(slots[ii].d_results));
        if (slots[ii].h_results)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_results));
        if (slots[ii].d_counts)
            CUDA_CHECK(cudaFree(slots[ii].d_counts));
        if (slots[ii].h_counts)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_counts));
        if (slots[ii].d_too_large)
            CUDA_CHECK(cudaFree(slots[ii].d_too_large));
        if (slots[ii].h_too_large)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_too_large));
        if (slots[ii].h_grouped_tasks)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_grouped_tasks));
        if (slots[ii].h_grouped_tiles)
            CUDA_CHECK(cudaFreeHost(slots[ii].h_grouped_tiles));
        free(slots[ii].h_fundamental_rlos);
    }
    free(slots);
}

static int drain_many_result_slot(AccelSearchManyResultSlot *slot,
                                  const AccelSearchManyDrainCtx *ctx, int wait)
{
    cudaError_t event_status;
    int copy_started = 0;

    if (!slot->in_use)
        return 1;

    if (wait)
    {
        accel_nvtx_push("many_result_slot_wait");
        CUDA_CHECK(cudaEventSynchronize(slot->ready_event));
        accel_nvtx_pop();
    }
    else
    {
        event_status = cudaEventQuery(slot->ready_event);
        if (event_status == cudaErrorNotReady)
            return 0;
        CUDA_CHECK(event_status);
    }

    for (int file_idx = 0; file_idx < ctx->file_count; file_idx++)
    {
        if (slot->h_too_large[file_idx] && !ctx->too_large_per_file[file_idx])
        {
            ctx->too_large_per_file[file_idx] = 1;
            if (ctx->cands_per_file[file_idx] != NULL)
            {
                g_slist_foreach(ctx->cands_per_file[file_idx],
                                free_accelcand, NULL);
                g_slist_free(ctx->cands_per_file[file_idx]);
                ctx->cands_per_file[file_idx] = NULL;
            }
        }
    }

    for (int file_idx = 0; file_idx < ctx->file_count; file_idx++)
    {
        unsigned long long int search_num = slot->h_counts[file_idx];
        SearchValue *file_results;
        SearchValue *file_results_host;

        if (ctx->too_large_per_file[file_idx] || search_num == 0)
            continue;
        if (search_num > (unsigned long long int)ctx->max_searchnum)
            search_num = (unsigned long long int)ctx->max_searchnum;

        file_results = slot->d_results + (long long)file_idx * ctx->max_searchnum;
        file_results_host =
            slot->h_results + (long long)file_idx * ctx->max_searchnum;

        if (!copy_started)
        {
            CUDA_CHECK(cudaStreamWaitEvent(ctx->copy_stream,
                                           slot->ready_event, 0));
            copy_started = 1;
        }
        finalize_search_sigmas(file_results, search_num, ctx->fundamental_size,
                               ctx->single_batch_size, ctx->numharmstages,
                               ctx->copy_stream);
        CUDA_CHECK(cudaMemcpyAsync(file_results_host, file_results,
                                   (size_t)search_num * sizeof(SearchValue),
                                   cudaMemcpyDeviceToHost, ctx->copy_stream));
        if (ctx->chunk_result_bytes != NULL)
            *ctx->chunk_result_bytes +=
                (long long)search_num * (long long)sizeof(SearchValue);
    }

    if (copy_started)
    {
        accel_nvtx_push("many_finalize_copy");
        CUDA_CHECK(cudaStreamSynchronize(ctx->copy_stream));
        accel_nvtx_pop();
    }

    for (int file_idx = 0; file_idx < ctx->file_count; file_idx++)
    {
        unsigned long long int search_num = slot->h_counts[file_idx];
        SearchValue *file_results_host =
            slot->h_results + (long long)file_idx * ctx->max_searchnum;

        if (ctx->too_large_per_file[file_idx] || search_num == 0)
            continue;
        if (search_num > (unsigned long long int)ctx->max_searchnum)
            search_num = (unsigned long long int)ctx->max_searchnum;
        if (search_num > 1)
        {
            accel_nvtx_push("many_chunk_sort");
            qsort(file_results_host, (size_t)search_num, sizeof(SearchValue),
                  compare_searchvalue_index_asc);
            accel_nvtx_pop();
        }
        accel_nvtx_push("many_chunk_insert");
        ctx->cands_per_file[file_idx] = insert_searchvalue_chunk_to_cands(
            ctx->fundamental_numrs, ctx->fundamental_numzs,
            ctx->fundamental_numws, slot->h_fundamental_rlos,
            ctx->fundamental_zlo, ctx->fundamental_wlo,
            ctx->proper_batch_size, slot->h_fundamental_rlos_count,
            ctx->numindeps_host,
            ctx->cands_per_file[file_idx], file_results_host, search_num,
            ctx->single_batch_size, ctx->numharmstages);
        accel_nvtx_pop();
    }

    slot->in_use = 0;
    return 1;
}

int accelsearch_GPU_z0_many(accelobs *obs_list, int file_count,
                         subharminfo **subharminfs,
                         GSList **cands_per_file,
                         int *too_large_per_file,
                         Cmdline *cmd)
{
    accelobs *obs0;
    int persistent_runtime = (cmd != NULL && cmd->keep_subharminfs);
    accel_gpu_runtime_t *runtime = persistent_runtime ? &g_accel_gpu_runtime : NULL;
    cudaStream_t main_stream = NULL;
    cudaStream_t sub_stream = NULL;
    cudaStream_t drain_stream = NULL;
    fcomplex *fkern_gpu = NULL;
    int **offset_array = NULL;
    int gpu_status = 0;
    long long chunk_iterations = 0;
    long long chunk_result_bytes = 0;

    if (file_count <= 0)
        return 0;

    obs0 = &obs_list[0];
    for (int file_idx = 0; file_idx < file_count; file_idx++)
    {
        cands_per_file[file_idx] = NULL;
        too_large_per_file[file_idx] = 0;
    }

    /* Parameter-tiled searches create their kernels inside the single-file
     * path. Keep DM prefetch/CPU2 waves, but use that path for each DM. */
    if (subharminfs == NULL || obs0->numharmstages <= 1)
    {
        fprintf(stderr, "[accel_many] using single-DM GPU searches for parameter tiles or one harmonic\n");
        for (int file_idx = 0; file_idx < file_count; file_idx++)
        {
            too_large_per_file[file_idx] = accelsearch_GPU(
                &obs_list[file_idx], subharminfs, &cands_per_file[file_idx], cmd);
            gpu_status |= too_large_per_file[file_idx];
        }
        return gpu_status;
    }

    int rstep = obs0->corr_uselen * ACCEL_DR;
    int single_loop = 1 << (obs0->numharmstages - 1);
    int stage_accum_enabled = accel_many_stage_accum_enabled_lib();
    int fundamental_wlo = NEAREST_INT(ACCEL_RDW * obs0->wlo) * ACCEL_DW;
    int fundamental_zlo = NEAREST_INT(ACCEL_RDZ * obs0->zlo) * ACCEL_DZ;
    int fundamental_numws = subharminfs[0][0].numkern_wdim;
    int fundamental_numzs = subharminfs[0][0].numkern_zdim;
    int fundamental_numrs = obs0->corr_uselen;
    long long fundamental_size =
        (long long)fundamental_numrs * fundamental_numzs * fundamental_numws;
    int *subw_host = (int *)calloc((size_t)single_loop *
                                       (size_t)fundamental_numws,
                                   sizeof(int));
    float *powcuts_host =
        (float *)malloc((size_t)obs0->numharmstages * sizeof(float));
    int *numharms_host =
        (int *)malloc((size_t)obs0->numharmstages * sizeof(int));
    double *numindeps_host =
        (double *)malloc((size_t)obs0->numharmstages * sizeof(double));

    if (subw_host == NULL || powcuts_host == NULL ||
        numharms_host == NULL || numindeps_host == NULL)
    {
        fprintf(stderr, "Failed to allocate accelsearch many constants\n");
        exit(EXIT_FAILURE);
    }

    {
        int id = 0;
        for (int ss = 0; ss < obs0->numharmstages; ss++)
        {
            int hs = (ss > 0) ? (1 << ss) : 1;
            powcuts_host[ss] = obs0->powcut[twon_to_index(hs)];
            numharms_host[ss] = hs;
            numindeps_host[ss] = (double)obs0->numindep[twon_to_index(hs)];
            for (int hh = 1; hh < hs; hh += 2)
            {
                double harm_fract = (double)hh / (double)hs;
                for (int ii = 0; ii < fundamental_numws; ii++)
                {
                    int ww = fundamental_wlo + ii * ACCEL_DW;
                    int subw = NEAREST_INT(ACCEL_RDW * ww * harm_fract) *
                               ACCEL_DW;
                    subw_host[id * fundamental_numws + ii] = subw;
                }
                id++;
            }
        }
    }

    if (persistent_runtime)
    {
        (void)prepare_persistent_runtime(obs0, subharminfs);
        main_stream = runtime->main_stream;
        sub_stream = runtime->sub_stream;
        drain_stream = runtime->drain_stream;
        fkern_gpu = runtime->fkern_gpu;
        offset_array = runtime->offset_array;
    }
    else
    {
        CUDA_CHECK(cudaStreamCreate(&main_stream));
        CUDA_CHECK(cudaStreamCreate(&sub_stream));
        CUDA_CHECK(cudaStreamCreate(&drain_stream));
        offset_array = alloc_offset_array_host(obs0->numharmstages);
        if (offset_array == NULL)
        {
            fprintf(stderr, "Failed to allocate accelsearch many offsets\n");
            exit(EXIT_FAILURE);
        }
        fkern_gpu = fkern_host_to_dev(subharminfs, obs0->numharmstages,
                                      offset_array);
        init_inds_array(stage_accum_enabled ? (1 + MAX(1, single_loop / 2))
                                            : single_loop * 2);
    }

    init_constant_device(subw_host, single_loop * fundamental_numws,
                         powcuts_host, numharms_host, numindeps_host,
                         obs0->numharmstages);
    prepare_accelobs_fft_many_on_gpu(obs_list, file_count, main_stream);

    {
        int max_map_size = (1 << obs0->numharmstages);
        MapEntry map[max_map_size];
        int map_array_size =
            (int)(((double)obs0->highestbin - obs0->rlo) /
                  ((double)obs0->corr_uselen * ACCEL_DR)) +
            1;
        int map_size = 0;
        double startr = obs0->rlo;
        double lastr = 0.0;
        double nextr = 0.0;
        int stage, harmtosum, harm;

        memset(map, 0, sizeof(map));
        for (int i = 0; i < max_map_size; i++)
        {
            map[i].value.startr_array =
                (double *)malloc((size_t)map_array_size * sizeof(double));
            map[i].value.lastr_array =
                (double *)malloc((size_t)map_array_size * sizeof(double));
            map[i].value.tuple_array =
                (StartrHarmTuple *)malloc((size_t)map_array_size *
                                          sizeof(StartrHarmTuple));
            if (map[i].value.startr_array == NULL ||
                map[i].value.lastr_array == NULL ||
                map[i].value.tuple_array == NULL)
            {
                fprintf(stderr, "Failed to allocate accelsearch many map\n");
                exit(EXIT_FAILURE);
            }
        }

        if (obs0->inmem)
        {
            fprintf(stderr, "inmem is not supported\n");
            exit(EXIT_FAILURE);
        }

        while (startr + rstep < obs0->highestbin)
        {
            nextr = startr + rstep;
            lastr = nextr - ACCEL_DR;
            for (stage = 1; stage < obs0->numharmstages; stage++)
            {
                harmtosum = 1 << stage;
                for (harm = 1; harm < harmtosum; harm += 2)
                {
                    subharminfo *shi = &subharminfs[stage][harm - 1];
                    MapKey key = {harmtosum, harm};
                    assert(map_size < max_map_size);
                    insertOrUpdateMap(map, &map_size, key, startr, lastr, shi,
                                      harmtosum, harm, max_map_size);
                }
            }
            startr = nextr;
        }

        if (map_size == 0)
        {
            freeMap(map, &max_map_size);
            gpu_status = 0;
            goto many_cleanup_constants;
        }

        int batch_size_max = 0;
        int ws_len_max = subharminfs[0][0].numkern_wdim;
        int zs_len_max = subharminfs[0][0].numkern_zdim;
        int fft_len_max = subharminfs[0][0].kern[0][0].fftlen;
        long long tmpdat_elems_max =
            (long long)fft_len_max * (long long)ws_len_max *
            (long long)zs_len_max;
        long long all_powers_elems =
            (long long)fundamental_numws * (long long)fundamental_numzs *
            (long long)fundamental_numrs;
        int subharm_count = 0;
        size_t input_fft_cache_bytes = 0;

        for (int i = 0; i < map_size; i++)
        {
            long long tmpdat_elems =
                (long long)map[i].value.shi->kern[0][0].fftlen *
                (long long)map[i].value.shi->numkern_wdim *
                (long long)map[i].value.shi->numkern_zdim;
            fft_len_max = MAX(map[i].value.shi->kern[0][0].fftlen,
                              fft_len_max);
            zs_len_max = MAX(map[i].value.shi->numkern_zdim, zs_len_max);
            ws_len_max = MAX(map[i].value.shi->numkern_wdim, ws_len_max);
            tmpdat_elems_max = MAX(tmpdat_elems, tmpdat_elems_max);
            all_powers_elems +=
                (long long)map[i].value.shi->numkern_wdim *
                (long long)map[i].value.shi->numkern_zdim *
                (long long)obs0->corr_uselen;
            subharm_count++;
            batch_size_max = MAX(map[i].value.count, batch_size_max);
        }

        for (int file_idx = 0; file_idx < file_count; file_idx++)
            input_fft_cache_bytes +=
                (size_t)obs_list[file_idx].numbins * sizeof(fcomplex);

        /* For z searches, share the requested r-block budget across DMs.
         * Keeping this based on the requested wave also bounds tail waves. */
        int requested_batch = obs0->numz > 1
                                  ? MAX(1, cmd->batchsize / cmd->dmbatch)
                                  : cmd->batchsize;
        int proper_batch_size = MIN(requested_batch, batch_size_max);
        long long result_plane_elems =
            (long long)fft_len_max * (long long)ws_len_max *
            (long long)zs_len_max;
        proper_batch_size = choose_auto_batch_size_many_lib(
            proper_batch_size, batch_size_max, file_count, tmpdat_elems_max,
            result_plane_elems, fundamental_size, all_powers_elems,
            subharm_count, obs0->corr_uselen, input_fft_cache_bytes,
            stage_accum_enabled);
        int total_proper_batch = proper_batch_size * file_count;
        long long array_size =
            (long long)total_proper_batch * (long long)sizeof(fcomplex) *
            tmpdat_elems_max;
        int grouped_stage_task_capacity =
            stage_accum_enabled ? MAX(1, single_loop / 2) : 0;
        int grouped_stage_tile_capacity = 0;
        long long grouped_pdata_elems_max = 0;
        long long grouped_tmpdat_elems_max = 0;
        size_t grouped_task_bytes = 0;
        size_t grouped_tile_bytes = 0;
        size_t grouped_pdata_bytes = 0;
        size_t grouped_tmpdat_bytes = 0;

        if (stage_accum_enabled)
        {
            int grouped_btiles =
                (total_proper_batch + ACCEL_GROUPED_PRE_BT - 1) /
                ACCEL_GROUPED_PRE_BT;
            if (grouped_stage_task_capacity > ACCEL_STAGE_GROUPED_MAX_TASKS)
            {
                fprintf(stderr, "Too many grouped many cuFFT stage tasks requested\n");
                exit(EXIT_FAILURE);
            }
            for (stage = 1; stage < obs0->numharmstages; stage++)
            {
                long long stage_pdata_elems = 0;
                long long stage_tmpdat_elems = 0;
                int stage_tile_count = 0;
                int stage_task_count = 0;

                harmtosum = 1 << stage;
                for (harm = 1; harm < harmtosum; harm += 2)
                {
                    MapKey k = {harmtosum, harm};
                    MapEntry *map_entry = getMap(map, map_size, k);
                    subharminfo *shi;
                    int ztiles;

                    if (map_entry == NULL)
                    {
                        fprintf(stderr, "map_entry should not be null\n");
                        exit(EXIT_FAILURE);
                    }
                    shi = map_entry->value.shi;
                    ztiles = (shi->numkern_zdim + ACCEL_GROUPED_PRE_ZT - 1) /
                             ACCEL_GROUPED_PRE_ZT;
                    stage_task_count++;
                    stage_pdata_elems +=
                        (long long)total_proper_batch *
                        (long long)shi->kern[0][0].fftlen;
                    stage_tmpdat_elems +=
                        (long long)total_proper_batch *
                        (long long)shi->kern[0][0].fftlen *
                        (long long)shi->numkern_wdim *
                        (long long)shi->numkern_zdim;
                    stage_tile_count += grouped_btiles * shi->numkern_wdim *
                                        ztiles;
                }
                grouped_pdata_elems_max =
                    MAX(grouped_pdata_elems_max, stage_pdata_elems);
                grouped_tmpdat_elems_max =
                    MAX(grouped_tmpdat_elems_max, stage_tmpdat_elems);
                grouped_stage_tile_capacity =
                    MAX(grouped_stage_tile_capacity, stage_tile_count);
                if (stage_task_count > grouped_stage_task_capacity)
                    grouped_stage_task_capacity = stage_task_count;
            }
            if (grouped_stage_task_capacity > ACCEL_STAGE_GROUPED_MAX_TASKS)
            {
                fprintf(stderr, "Too many grouped many cuFFT stage tasks requested\n");
                exit(EXIT_FAILURE);
            }
            grouped_task_bytes =
                (size_t)grouped_stage_task_capacity *
                sizeof(AccelFftAccumulateTask);
            grouped_tile_bytes =
                (size_t)grouped_stage_tile_capacity *
                sizeof(AccelFftPreTile);
            grouped_pdata_bytes =
                (size_t)grouped_pdata_elems_max * sizeof(fcomplex);
            grouped_tmpdat_bytes =
                (size_t)grouped_tmpdat_elems_max * sizeof(fcomplex);
            if ((long long)grouped_tmpdat_bytes > array_size)
                array_size = (long long)grouped_tmpdat_bytes;
        }
        size_t subharmonics_bytes =
            stage_accum_enabled
                ? 0
                : (size_t)single_loop * (size_t)total_proper_batch *
                      sizeof(SubharmonicMap);
        size_t fundamentals_host_bytes =
            (size_t)total_proper_batch * sizeof(ffdotpows_cu);
        size_t subharmonics_desc_host_bytes =
            (size_t)(stage_accum_enabled ? 1 : single_loop) *
            (size_t)total_proper_batch * sizeof(ffdotpows_cu);
        /* Sizing candidate result slots strictly by batch dimensions without arbitrary 0.75 margin */
        int search_num_base = proper_batch_size;
        long long single_search_size =
            (long long)sizeof(SearchValue) * fft_len_max * ws_len_max *
            zs_len_max;
        long long search_results_size =
            (long long)search_num_base * single_search_size;
        if (obs0->numz > 1)
        {
            long long wave_bytes = accel_cap_search_results_size_lib(
                search_results_size * file_count, 512);
            search_results_size = MAX((long long)sizeof(SearchValue),
                                     wave_bytes / file_count);
        }
        int max_searchnum =
            (int)(search_results_size / (long long)sizeof(SearchValue));
        size_t all_search_results_bytes =
            (size_t)file_count * (size_t)max_searchnum * sizeof(SearchValue);
        size_t counts_bytes =
            (size_t)file_count * sizeof(unsigned long long int);
        size_t too_large_bytes = (size_t)file_count * sizeof(int);
        size_t many_grouped_tasks_host_bytes =
            stage_accum_enabled
                ? grouped_task_bytes * (size_t)obs0->numharmstages
                : 0;
        size_t many_grouped_tiles_host_bytes =
            stage_accum_enabled
                ? grouped_tile_bytes * (size_t)obs0->numharmstages
                : 0;
        fcomplex *full_tmpdat_array = NULL;
        fcomplex *grouped_pdata_array = NULL;
        AccelFftAccumulateTask *grouped_tasks_dev = NULL;
        AccelFftPreTile *grouped_tiles_dev = NULL;
        SubharmonicMap *subharmonics_add = NULL;
        SubharmonicMap *subharmonics_add_host = NULL;
        ffdotpows_cu *fundamentals_host = NULL;
        ffdotpows_cu *subharmonics_desc_host = NULL;
        AccelSearchManyResultSlot *result_slots = NULL;
        int result_slot_count = 0;
        int result_head = 0;
        int result_tail = 0;
        int result_inflight = 0;
        long long *fundamental_rlos =
            (long long *)malloc((size_t)batch_size_max * sizeof(long long));

        if (fundamental_rlos == NULL)
        {
            fprintf(stderr, "Failed to allocate accelsearch many rlos\n");
            exit(EXIT_FAILURE);
        }

        if (accel_many_mem_debug_enabled_lib())
        {
            double full_tmp_mib = accel_bytes_to_mib((double)array_size);
            double old_full_tmp_mib =
                accel_bytes_to_mib((double)total_proper_batch *
                                   (double)sizeof(fcomplex) *
                                   (double)fft_len_max *
                                   (double)ws_len_max *
                                   (double)zs_len_max);
            double all_powers_mib =
                accel_bytes_to_mib((double)total_proper_batch *
                                   (double)all_powers_elems *
                                   (double)sizeof(float));
            double accum_powers_mib =
                accel_bytes_to_mib((double)total_proper_batch *
                                   (double)fundamental_size *
                                   (double)sizeof(float));
            double all_rinds_mib =
                accel_bytes_to_mib((double)total_proper_batch *
                                   (double)subharm_count *
                                   (double)obs0->corr_uselen *
                                   (double)sizeof(unsigned short));
            double accum_rinds_mib =
                accel_bytes_to_mib((double)total_proper_batch *
                                   (double)MAX(1, grouped_stage_task_capacity) *
                                   (double)obs0->corr_uselen *
                                   (double)sizeof(unsigned short));
            double result_slots_mib =
                accel_bytes_to_mib((double)accel_many_result_slots_lib() *
                                   (double)all_search_results_bytes);
            double fft_cache_mib =
                accel_bytes_to_mib((double)input_fft_cache_bytes);

            fprintf(stderr,
                    "[accel_many_mem] stage_accum=%d files=%d proper_batch=%d total_batch=%d subharms=%d full_tmp=%.2fMiB old_full_tmp=%.2fMiB grouped_pdata=%.2fMiB grouped_tmp=%.2fMiB powers_all=%.2fMiB powers_accum=%.2fMiB rinds_all=%.2fMiB rinds_accum=%.2fMiB result_slots=%.2fMiB fft_cache=%.2fMiB subharm_maps=%.2fMiB desc_host=%.2fMiB\n",
                    stage_accum_enabled, file_count, proper_batch_size,
                    total_proper_batch, subharm_count, full_tmp_mib,
                    old_full_tmp_mib,
                    accel_bytes_to_mib((double)grouped_pdata_bytes),
                    accel_bytes_to_mib((double)grouped_tmpdat_bytes),
                    all_powers_mib, accum_powers_mib,
                    all_rinds_mib, accum_rinds_mib, result_slots_mib,
                    fft_cache_mib,
                    accel_bytes_to_mib((double)subharmonics_bytes),
                    accel_bytes_to_mib((double)subharmonics_desc_host_bytes));
        }

        CUDA_CHECK(cudaMallocAsync((void **)&full_tmpdat_array,
                                   (size_t)array_size, main_stream));
        if (stage_accum_enabled)
        {
            CUDA_CHECK(cudaMallocAsync((void **)&grouped_pdata_array,
                                       grouped_pdata_bytes, main_stream));
            CUDA_CHECK(cudaMallocAsync((void **)&grouped_tasks_dev,
                                       grouped_task_bytes, main_stream));
            CUDA_CHECK(cudaMallocAsync((void **)&grouped_tiles_dev,
                                       grouped_tile_bytes, main_stream));
        }
        if (subharmonics_bytes > 0)
            CUDA_CHECK(cudaMallocAsync((void **)&subharmonics_add,
                                       subharmonics_bytes, main_stream));

        if (subharmonics_bytes > 0)
            CUDA_CHECK(cudaHostAlloc((void **)&subharmonics_add_host,
                                     subharmonics_bytes,
                                     cudaHostAllocDefault));
        fundamentals_host = (ffdotpows_cu *)malloc(fundamentals_host_bytes);
        subharmonics_desc_host =
            (ffdotpows_cu *)malloc(subharmonics_desc_host_bytes);
        if (fundamentals_host == NULL || subharmonics_desc_host == NULL)
        {
            fprintf(stderr, "Failed to allocate accelsearch many descriptors\n");
            exit(EXIT_FAILURE);
        }
        init_many_result_slots(&result_slots, &result_slot_count,
                               all_search_results_bytes,
                               all_search_results_bytes,
                               counts_bytes, too_large_bytes,
                               (size_t)batch_size_max,
                               many_grouped_tasks_host_bytes,
                               many_grouped_tiles_host_bytes);

        int batch_size = map[0].value.count;
        int current_batch = -1;
        long long single_batch_size =
            (long long)obs0->numharmstages * proper_batch_size *
            fundamental_size;
        AccelSearchManyDrainCtx drain_ctx;

        memset(&drain_ctx, 0, sizeof(drain_ctx));
        drain_ctx.fundamental_numrs = fundamental_numrs;
        drain_ctx.fundamental_numzs = fundamental_numzs;
        drain_ctx.fundamental_numws = fundamental_numws;
        drain_ctx.fundamental_zlo = fundamental_zlo;
        drain_ctx.fundamental_wlo = fundamental_wlo;
        drain_ctx.proper_batch_size = proper_batch_size;
        drain_ctx.numharmstages = obs0->numharmstages;
        drain_ctx.max_searchnum = max_searchnum;
        drain_ctx.file_count = file_count;
        drain_ctx.fundamental_size = fundamental_size;
        drain_ctx.single_batch_size = single_batch_size;
        drain_ctx.numindeps_host = numindeps_host;
        drain_ctx.copy_stream = drain_stream;
        drain_ctx.cands_per_file = cands_per_file;
        drain_ctx.too_large_per_file = too_large_per_file;
        drain_ctx.chunk_result_bytes = &chunk_result_bytes;

        for (int j = 0; j < batch_size; j += proper_batch_size)
        {
            AccelSearchManyResultSlot *slot;
            int current_batch_size =
                proper_batch_size < batch_size - j ? proper_batch_size
                                                   : batch_size - j;
            int total_current_batch = current_batch_size * file_count;
            ffdotpows_cu *fundamentals = fundamentals_host;
            double *startr_array = map[0].value.startr_array;
            double *lastr_array = map[0].value.lastr_array;
            int kk = 0;
            int num_expand = 0;

            /* ---- Pipeline: ensure at least one free result slot ---- */
            while (result_inflight >= result_slot_count)
            {
                (void)drain_many_result_slot(&result_slots[result_head],
                                             &drain_ctx, 1);
                result_head = (result_head + 1) % result_slot_count;
                result_inflight--;
            }

            current_batch++;
            slot = &result_slots[result_tail];
            accel_nvtx_push("many_fund_gen");
            subharm_fderivs_vol_cu_batch_many(
                fundamentals, 1, 1, startr_array + j, lastr_array + j,
                &subharminfs[0][0], obs_list, file_count, main_stream,
                full_tmpdat_array, full_tmpdat_array, current_batch_size,
                fkern_gpu, 0, j);
            accel_nvtx_pop();
            if (gpu_status)
                break;

            for (int ib = 0; ib < current_batch_size; ib++)
                fundamental_rlos[j + ib] = fundamentals[ib].rlo;

            memset(slot->h_counts, 0, counts_bytes);
            for (int file_idx = 0; file_idx < file_count; file_idx++)
                slot->h_too_large[file_idx] = too_large_per_file[file_idx];
            if ((size_t)(j + current_batch_size) > slot->h_fundamental_rlos_count)
            {
                fprintf(stderr,
                        "many result slot rlo cache is too small (%d + %d > %zu)\n",
                        j, current_batch_size, slot->h_fundamental_rlos_count);
                gpu_status = 1;
                break;
            }
            memcpy(slot->h_fundamental_rlos + j, fundamental_rlos + j,
                   (size_t)current_batch_size * sizeof(long long));
            CUDA_CHECK(cudaMemsetAsync(slot->d_counts, 0, counts_bytes,
                                       main_stream));
            CUDA_CHECK(cudaMemcpyAsync(slot->d_too_large, slot->h_too_large,
                                       too_large_bytes,
                                       cudaMemcpyHostToDevice, main_stream));

            chunk_iterations++;
            if (stage_accum_enabled)
            {
                int grouped_rinds_base_idx = 1;
                ffdotpows_cu *subharmonics_scratch = subharmonics_desc_host;

                accel_nvtx_push("many_stage0_search");
                search_accumulated_stage_many(
                    fundamentals, 0, obs0->numharmstages, current_batch_size,
                    file_count, main_stream, slot->d_results, slot->d_counts,
                    (long long)(current_batch * single_batch_size),
                    proper_batch_size, max_searchnum, slot->d_too_large, 0,
                    fundamental_numrs);
                accel_nvtx_pop();
                debug_many_stage_counts("stage0", current_batch, j, 0, slot,
                                        file_count, counts_bytes,
                                        too_large_bytes, max_searchnum,
                                        main_stream);

                kk = 0;
                for (stage = 1; stage < obs0->numharmstages; stage++)
                {
                    int stage_task_count = 0;
                    int stage_tile_count = 0;
                    int group_count = 0;
                    int group_fftlen[ACCEL_STAGE_GROUPED_MAX_TASKS];
                    int group_tile_start[ACCEL_STAGE_GROUPED_MAX_TASKS];
                    int group_tile_count[ACCEL_STAGE_GROUPED_MAX_TASKS];
                    int task_group_idx[ACCEL_STAGE_GROUPED_MAX_TASKS];
                    long long group_total_ffts[ACCEL_STAGE_GROUPED_MAX_TASKS];
                    long long group_tmp_base_elems[ACCEL_STAGE_GROUPED_MAX_TASKS];
                    long long stage_pdata_elems = 0;
                    long long stage_tmp_elems = 0;
                    AccelFftAccumulateTask *grouped_tasks_host;
                    AccelFftPreTile *grouped_tiles_host;

                    if (slot->h_grouped_tasks == NULL ||
                        slot->h_grouped_tiles == NULL)
                    {
                        fprintf(stderr, "Grouped many cuFFT host metadata buffers are not allocated\n");
                        exit(EXIT_FAILURE);
                    }
                    grouped_tasks_host =
                        slot->h_grouped_tasks +
                        (size_t)stage *
                            (size_t)grouped_stage_task_capacity;
                    grouped_tiles_host =
                        slot->h_grouped_tiles +
                        (size_t)stage *
                            (size_t)grouped_stage_tile_capacity;

                    harmtosum = 1 << stage;
                    for (harm = 1; harm < harmtosum; harm += 2)
                    {
                        MapKey k = {harmtosum, harm};
                        MapEntry *map_entry = getMap(map, map_size, k);
                        subharminfo *shi_local;
                        AccelFftAccumulateTask *group_task;
                        long long pdata_offset;
                        int inds_buffer_idx;
                        int group_idx;
                        long long task_ffts;

                        if (map_entry == NULL)
                        {
                            fprintf(stderr, "map_entry should not be null\n");
                            exit(EXIT_FAILURE);
                        }
                        if (stage_task_count >= grouped_stage_task_capacity ||
                            stage_task_count >= ACCEL_STAGE_GROUPED_MAX_TASKS)
                        {
                            fprintf(stderr, "Too many grouped many cuFFT stage tasks\n");
                            exit(EXIT_FAILURE);
                        }

                        shi_local = map_entry->value.shi;
                        pdata_offset = stage_pdata_elems;
                        stage_pdata_elems +=
                            (long long)total_current_batch *
                            (long long)shi_local->kern[0][0].fftlen;
                        if ((size_t)stage_pdata_elems * sizeof(fcomplex) >
                            grouped_pdata_bytes)
                        {
                            fprintf(stderr, "Grouped many cuFFT pdata buffer is too small\n");
                            exit(EXIT_FAILURE);
                        }

                        group_task = &grouped_tasks_host[stage_task_count];
                        inds_buffer_idx =
                            grouped_rinds_base_idx + stage_task_count;
                        accel_nvtx_push("many_subharm_group_prepare");
                        subharm_fderivs_vol_cu_batch_many_accumulate_prepare(
                            subharmonics_scratch, fundamentals,
                            map_entry->key.harmtosum, map_entry->key.harm,
                            map_entry->value.startr_array + j,
                            map_entry->value.lastr_array + j, shi_local,
                            obs_list, file_count,
                            main_stream, full_tmpdat_array, full_tmpdat_array,
                            current_batch_size,
                            fkern_gpu + offset_array[stage][harm - 1],
                            inds_buffer_idx, kk, j,
                            grouped_pdata_array + pdata_offset, group_task);
                        accel_nvtx_pop();

                        group_idx = -1;
                        for (int gi = 0; gi < group_count; gi++)
                        {
                            if (group_fftlen[gi] == group_task->fftlen)
                            {
                                group_idx = gi;
                                break;
                            }
                        }
                        if (group_idx < 0)
                        {
                            if (group_count >= ACCEL_STAGE_GROUPED_MAX_TASKS)
                            {
                                fprintf(stderr, "Too many grouped many cuFFT fftlen groups\n");
                                exit(EXIT_FAILURE);
                            }
                            group_idx = group_count++;
                            group_fftlen[group_idx] = group_task->fftlen;
                            group_total_ffts[group_idx] = 0;
                            group_tmp_base_elems[group_idx] = 0;
                            group_tile_start[group_idx] = 0;
                            group_tile_count[group_idx] = 0;
                        }
                        task_ffts =
                            (long long)group_task->batch_size *
                            (long long)group_task->ws_len *
                            (long long)group_task->zs_len;
                        group_task->fft_base =
                            group_total_ffts[group_idx] *
                            (long long)group_task->fftlen;
                        group_total_ffts[group_idx] += task_ffts;
                        task_group_idx[stage_task_count] = group_idx;
                        stage_task_count++;
                        kk++;
                    }

                    for (int gi = 0; gi < group_count; gi++)
                    {
                        group_tmp_base_elems[gi] = stage_tmp_elems;
                        for (int ti = 0; ti < stage_task_count; ti++)
                        {
                            if (task_group_idx[ti] == gi)
                                grouped_tasks_host[ti].fft_base +=
                                    stage_tmp_elems;
                        }
                        stage_tmp_elems +=
                            group_total_ffts[gi] *
                            (long long)group_fftlen[gi];
                    }
                    if ((size_t)stage_tmp_elems * sizeof(fcomplex) >
                        grouped_tmpdat_bytes)
                    {
                        fprintf(stderr, "Grouped many cuFFT tmp buffer is too small\n");
                        exit(EXIT_FAILURE);
                    }

                    stage_tile_count = 0;
                    for (int gi = 0; gi < group_count; gi++)
                    {
                        group_tile_start[gi] = stage_tile_count;
                        for (int ti = 0; ti < stage_task_count; ti++)
                        {
                            AccelFftAccumulateTask *task;
                            int task_ztiles;

                            if (task_group_idx[ti] != gi)
                                continue;
                            task = &grouped_tasks_host[ti];
                            task_ztiles =
                                (task->zs_len + ACCEL_GROUPED_PRE_ZT - 1) /
                                ACCEL_GROUPED_PRE_ZT;
                            for (int ww = 0; ww < task->ws_len; ww++)
                            {
                                for (int ztile = 0; ztile < task_ztiles;
                                     ztile++)
                                {
                                    for (int bb = 0; bb < task->batch_size;
                                         bb += ACCEL_GROUPED_PRE_BT)
                                    {
                                        if (stage_tile_count >=
                                            grouped_stage_tile_capacity)
                                        {
                                            fprintf(stderr, "Grouped many cuFFT tile buffer is too small\n");
                                            exit(EXIT_FAILURE);
                                        }
                                        grouped_tiles_host[stage_tile_count].task_idx = ti;
                                        grouped_tiles_host[stage_tile_count].b = bb;
                                        grouped_tiles_host[stage_tile_count].w = ww;
                                        grouped_tiles_host[stage_tile_count].ztile = ztile;
                                        stage_tile_count++;
                                    }
                                }
                            }
                        }
                        group_tile_count[gi] =
                            stage_tile_count - group_tile_start[gi];
                    }

                    accel_nvtx_push("many_stage_group_h2d");
                    CUDA_CHECK(cudaMemcpyAsync(
                        grouped_tasks_dev, grouped_tasks_host,
                        (size_t)stage_task_count *
                            sizeof(AccelFftAccumulateTask),
                        cudaMemcpyHostToDevice, main_stream));
                    CUDA_CHECK(cudaMemcpyAsync(
                        grouped_tiles_dev, grouped_tiles_host,
                        (size_t)stage_tile_count * sizeof(AccelFftPreTile),
                        cudaMemcpyHostToDevice, main_stream));
                    accel_nvtx_pop();

                    accel_nvtx_push("many_stage_grouped_accum_search");
                    do_fft_grouped_accumulate_stage_many(
                        grouped_tasks_dev, stage_task_count,
                        grouped_tiles_dev, group_count, group_fftlen,
                        group_tmp_base_elems, group_total_ffts,
                        group_tile_start, group_tile_count,
                        total_current_batch, current_batch_size, file_count,
                        fundamentals, full_tmpdat_array, main_stream, NULL,
                        NULL, NULL, stage, obs0->numharmstages,
                        slot->d_results, slot->d_counts,
                        (long long)(current_batch * single_batch_size),
                        max_searchnum, slot->d_too_large);
                    accel_nvtx_pop();
                    debug_many_stage_counts("grouped_stage", current_batch,
                                            j, stage, slot, file_count,
                                            counts_bytes, too_large_bytes,
                                            max_searchnum, main_stream);
                }
            }
            else
            {
                for (stage = 1; stage < obs0->numharmstages; stage++)
                {
                    harmtosum = 1 << stage;
                    num_expand += harmtosum / 2;
                    for (harm = 1; harm < harmtosum; harm += 2)
                    {
                        MapKey k = {harmtosum, harm};
                        MapEntry *map_entry = getMap(map, map_size, k);
                        ffdotpows_cu *subharmonics_batch =
                            subharmonics_desc_host +
                            ((size_t)kk * (size_t)total_proper_batch);
                        SubharmonicMap *batch_subharmonics_add_host =
                            subharmonics_add_host +
                            ((size_t)kk * (size_t)total_current_batch);

                        if (map_entry == NULL)
                        {
                            fprintf(stderr, "map_entry should not be null\n");
                            exit(EXIT_FAILURE);
                        }

                        accel_nvtx_push("many_subharm_gen");
                        subharm_fderivs_vol_cu_batch_many(
                            subharmonics_batch, map_entry->key.harmtosum,
                            map_entry->key.harm,
                            map_entry->value.startr_array + j,
                            map_entry->value.lastr_array + j,
                            map_entry->value.shi, obs_list, file_count,
                            main_stream, full_tmpdat_array, full_tmpdat_array,
                            current_batch_size,
                            fkern_gpu + offset_array[stage][harm - 1], kk, j);
                        accel_nvtx_pop();
                        if (gpu_status)
                            break;

                        accel_nvtx_push("many_subharm_host_meta");
                        for (int item = 0; item < total_current_batch; item++)
                        {
                            batch_subharmonics_add_host[item].harm_fract = kk;
                            batch_subharmonics_add_host[item].subharmonic_numrs =
                                subharmonics_batch[item].numrs;
                            batch_subharmonics_add_host[item].subharmonic_numzs =
                                subharmonics_batch[item].numzs;
                            batch_subharmonics_add_host[item].subharmonic_powers =
                                subharmonics_batch[item].powers;
                            batch_subharmonics_add_host[item].subharmonic_rinds =
                                subharmonics_batch[item].rinds;
                            batch_subharmonics_add_host[item].subharmonic_zinds =
                                subharmonics_batch[item].zinds;
                            batch_subharmonics_add_host[item].subharmonic_wlo =
                                subharmonics_batch[item].wlo;
                        }
                        accel_nvtx_pop();
                        kk++;
                    }
                    if (gpu_status)
                        break;
                }
                if (gpu_status)
                    break;

                accel_nvtx_push("many_subharm_pack");
                CUDA_CHECK(cudaMemcpyAsync(
                    subharmonics_add, subharmonics_add_host,
                    (size_t)num_expand * (size_t)total_current_batch *
                        sizeof(SubharmonicMap),
                    cudaMemcpyHostToDevice, main_stream));
                accel_nvtx_pop();

                fuse_add_search_batch_many(
                    fundamentals, subharmonics_add, obs0->numharmstages - 1,
                    current_batch_size, file_count, main_stream,
                    slot->d_results, slot->d_counts,
                    (long long)(current_batch * single_batch_size),
                    proper_batch_size, max_searchnum, slot->d_too_large, 0,
                    fundamental_numrs);
            }

            accel_nvtx_push("many_count_copy");
            CUDA_CHECK(cudaMemcpyAsync(slot->h_too_large, slot->d_too_large,
                                       too_large_bytes,
                                       cudaMemcpyDeviceToHost,
                                       main_stream));
            CUDA_CHECK(cudaMemcpyAsync(slot->h_counts, slot->d_counts,
                                       counts_bytes,
                                       cudaMemcpyDeviceToHost,
                                       main_stream));
            CUDA_CHECK(cudaEventRecord(slot->ready_event, main_stream));
            accel_nvtx_pop();
            slot->batch_start = j;
            slot->current_batch = current_batch;
            slot->current_batch_size = current_batch_size;
            slot->in_use = 1;
            result_tail = (result_tail + 1) % result_slot_count;
            result_inflight++;

            /* ---- Pipeline: free batch memory (async), then drain ----
             * GPU is already executing the just-submitted chunk.
             * Free memory first (queued on stream), then try to drain
             * completed slots while the GPU stays busy.
             */
            free_subharmonic_cu_batch(subharmonics_add_host,
                                      total_current_batch, num_expand,
                                      main_stream);
            free_ffdotpows_cu_batch(fundamentals, total_current_batch,
                                    main_stream);

            while (result_inflight > 0)
            {
                int drain_status = drain_many_result_slot(
                    &result_slots[result_head], &drain_ctx, 0);
                if (drain_status == 0)
                    break;
                result_head = (result_head + 1) % result_slot_count;
                result_inflight--;
            }
        }

        while (!gpu_status && result_inflight > 0)
        {
            (void)drain_many_result_slot(&result_slots[result_head],
                                         &drain_ctx, 1);
            result_head = (result_head + 1) % result_slot_count;
            result_inflight--;
        }

        if (gpu_status)
        {
            for (int file_idx = 0; file_idx < file_count; file_idx++)
            {
                too_large_per_file[file_idx] = 1;
                if (cands_per_file[file_idx] != NULL)
                {
                    g_slist_foreach(cands_per_file[file_idx], free_accelcand, NULL);
                    g_slist_free(cands_per_file[file_idx]);
                    cands_per_file[file_idx] = NULL;
                }
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(main_stream));
        CUDA_CHECK(cudaStreamSynchronize(sub_stream));
        if (!persistent_runtime)
            free_many_result_slots(result_slots, result_slot_count);
        result_slots = NULL;
        result_slot_count = 0;
        CUDA_CHECK(cudaFreeAsync(full_tmpdat_array, main_stream));
        if (grouped_pdata_array)
            CUDA_CHECK(cudaFreeAsync(grouped_pdata_array, main_stream));
        if (grouped_tasks_dev)
            CUDA_CHECK(cudaFreeAsync(grouped_tasks_dev, main_stream));
        if (grouped_tiles_dev)
            CUDA_CHECK(cudaFreeAsync(grouped_tiles_dev, main_stream));
        if (subharmonics_add)
            CUDA_CHECK(cudaFreeAsync(subharmonics_add, main_stream));
        CUDA_CHECK(cudaStreamSynchronize(main_stream));
        if (subharmonics_add_host)
            CUDA_CHECK(cudaFreeHost(subharmonics_add_host));
        free(fundamentals_host);
        free(subharmonics_desc_host);
        free(fundamental_rlos);
        freeMap(map, &max_map_size);
    }

many_cleanup_constants:
    if (!persistent_runtime)
    {
        clear_cache();
        if (fkern_gpu)
            CUDA_CHECK(cudaFree(fkern_gpu));
        free_offset_array_host(offset_array, obs0->numharmstages);
        free_inds_array();
        CUDA_CHECK(cudaStreamSynchronize(main_stream));
        CUDA_CHECK(cudaStreamSynchronize(sub_stream));
        CUDA_CHECK(cudaStreamSynchronize(drain_stream));
        CUDA_CHECK(cudaStreamDestroy(main_stream));
        CUDA_CHECK(cudaStreamDestroy(sub_stream));
        CUDA_CHECK(cudaStreamDestroy(drain_stream));
    }
    free(subw_host);
    free(powcuts_host);
    free(numharms_host);
    free(numindeps_host);

    /* The many path marks an overflowing DM and discards its partial list.
     * Rerun that DM with the existing bounded-result retry implementation. */
    gpu_status = 0;
    for (int file_idx = 0; file_idx < file_count; file_idx++)
    {
        if (too_large_per_file[file_idx])
        {
            Cmdline retry_cmd = *cmd;
            retry_cmd.batchsize = 1;
            fprintf(stderr, "[accel_many] retrying DM %d with single-DM GPU search after result overflow\n",
                    file_idx);
            /* One r block, all harmonic stages: every cell can emit a hit.
             * This bounds memory without lossy or order-changing kk chunks. */
            too_large_per_file[file_idx] = accelsearch_GPU_impl(
                &obs_list[file_idx], subharminfs, &cands_per_file[file_idx], &retry_cmd, 1);
        }
        gpu_status |= too_large_per_file[file_idx];
    }

    return gpu_status;
}

static double cpu2_wall_seconds(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1.0e-6;
}

/* Share the original CPU2 selection step with the nonzero-z GPU refiner,
 * so that candidates removed by harmonic filtering are never fitted. */
int accelsearch_CPU2_trim_candidates(GSList **cands, const Cmdline *cmd,
                                    AccelCpu2Timing *timing)
{
    int numcands = g_slist_length(*cands);
    double stage_start;
    printf("numcands after while:%d\n", numcands);
    if (numcands == 0)
        return numcands;

    accel_nvtx_push("CPU2 sort");
    if (timing)
        stage_start = cpu2_wall_seconds();
    *cands = sort_accelcands(*cands);
    if (timing)
        timing->sort_s += cpu2_wall_seconds() - stage_start;
    accel_nvtx_pop();

    if ((cmd->numharm > 1) && !(cmd->noharmremoveP))
    {
        accel_nvtx_push("CPU2 harmonic_elim");
        if (timing)
            stage_start = cpu2_wall_seconds();
        *cands = eliminate_harmonics(*cands, &numcands);
        if (timing)
            timing->harmonic_s += cpu2_wall_seconds() - stage_start;
        accel_nvtx_pop();
    }
    return numcands;
}

static void accelsearch_CPU2_impl(GSList **cands, accelobs *obs, infodata *idata,
                                  Cmdline *cmd, int cleanup_obs, int trimmed,
                                  AccelCandExecutor *executor,
                                  AccelCpu2Timing *timing)
{
    /* Candidate list trimming and optimization */
    int ii;
    int numcands;
    accelcand **cand_array = NULL;
    AccelCandBatchWorkspace *cand_ws = NULL;
    int omp_threads = 1;
    accelcand *cand;
    fourierprops *props;
    double stage_start;

#ifdef _OPENMP
    if (executor == NULL)
    {
        if (cmd != NULL && cmd->ncpus > 1)
            omp_threads = cmd->ncpus;
        omp_set_dynamic(0);
        omp_set_num_threads(omp_threads);
    }
#endif

    accel_nvtx_push("CPU2 optimize_output");
    numcands = trimmed ? g_slist_length(*cands) :
        accelsearch_CPU2_trim_candidates(cands, cmd, timing);

    if (numcands > 0)
    {
        size_t props_count = (size_t)numcands;

        cand_array = accelcand_array_from_list(*cands, numcands);

        /* Now optimize each candidate and its harmonics */
        accel_nvtx_push("CPU2 optimize_accelcand");
        if (timing)
            stage_start = cpu2_wall_seconds();
        if (executor)
            cand_ws = optimize_accelcand_batch_executor(cand_array, numcands,
                                                        obs, executor);
        else
            cand_ws = optimize_accelcand_batch(cand_array, numcands, obs,
                                                omp_threads);
        if (timing)
            timing->optimize_s += cpu2_wall_seconds() - stage_start;
        accel_nvtx_pop();

        /* Calculate the properties of the fundamentals */
        accel_nvtx_push("CPU2 calc_props");
        if (timing)
            stage_start = cpu2_wall_seconds();
        props = (fourierprops *)calloc(props_count, sizeof(fourierprops));
        if (props == NULL)
        {
            perror("calloc");
            accel_nvtx_pop();
            accel_nvtx_pop();
            exit(EXIT_FAILURE);
        }
        for (ii = 0; ii < numcands; ii++)
        {
            cand = cand_array[ii];
            validate_cpu2_candidate(cand, ii, numcands, obs);
            /* In case the fundamental harmonic is not significant,  */
            /* send the originally determined r and z from the       */
            /* harmonic sum in the search.  Note that the derivs are */
            /* not used for the computations with the fundamental.   */
            calc_props(cand->derivs[0], cand->r, cand->z, cand->w, props + ii);
            /* Override the error estimates based on power */
            props[ii].rerr = (float)(ACCEL_DR) / cand->numharm;
            props[ii].zerr = (float)(ACCEL_DZ) / cand->numharm;
            props[ii].werr = (float)(ACCEL_DW) / cand->numharm;
        }
        if (timing)
            timing->props_s += cpu2_wall_seconds() - stage_start;
        accel_nvtx_pop();

        /* Write the fundamentals to the output text file */
        accel_nvtx_push("CPU2 output_fundamentals");
        if (timing)
            stage_start = cpu2_wall_seconds();
        output_fundamentals_from_array(props, cand_array, numcands, obs, idata);
        accel_nvtx_pop();

        /* Write the harmonics to the output text file */
        accel_nvtx_push("CPU2 output_harmonics");
        output_harmonics_from_array(cand_array, numcands, obs, idata);
        accel_nvtx_pop();

        /* Write the fundamental fourierprops to the cand file */
        accel_nvtx_push("CPU2 write_cand");
        obs->workfile = chkfopen(obs->candnm, "wb");
        chkfwrite(props, sizeof(fourierprops), numcands, obs->workfile);
        fclose(obs->workfile);
        accel_nvtx_pop();
        if (timing)
            timing->output_s += cpu2_wall_seconds() - stage_start;
        free_accelcand_batch_workspace(cand_ws);
        cand_ws = NULL;
        free(props);
        free(cand_array);
        cand_array = NULL;
        printf("\n\n");
    }
    else
    {
        printf("No candidates above sigma = %.2f were found.\n\n", obs->sigma);
    }

    printf("Final candidates in binary format are in '%s'.\n", obs->candnm);
    printf("Final Candidates in a text format are in '%s'.\n\n", obs->accelnm);

    if (cleanup_obs)
    {
        free_accelobs_gpu_cache(obs);
        free_accelobs(obs);
    }
    free(cand_array);
    g_slist_foreach(*cands, free_accelcand, NULL);
    g_slist_free(*cands);
    obs = NULL;
    idata = NULL;
    cands = NULL;
    accel_nvtx_pop();
}

void accelsearch_CPU2(GSList **cands, accelobs *obs, infodata *idata, Cmdline *cmd)
{
    accelsearch_CPU2_impl(cands, obs, idata, cmd, 1, 0, NULL, NULL);
}

void accelsearch_CPU2_nocleanup(GSList **cands, accelobs *obs, infodata *idata,
                                Cmdline *cmd)
{
    accelsearch_CPU2_impl(cands, obs, idata, cmd, 0, 0, NULL, NULL);
}

void accelsearch_CPU2_nocleanup_timed(GSList **cands, accelobs *obs,
                                      infodata *idata, Cmdline *cmd,
                                      AccelCandExecutor *executor,
                                      AccelCpu2Timing *timing)
{
    accelsearch_CPU2_impl(cands, obs, idata, cmd, 0, 0, executor, timing);
}

void accelsearch_CPU2_trimmed_nocleanup_timed(GSList **cands, accelobs *obs,
                                             infodata *idata, Cmdline *cmd,
                                             AccelCandExecutor *executor,
                                             AccelCpu2Timing *timing)
{
    accelsearch_CPU2_impl(cands, obs, idata, cmd, 0, 1, executor, timing);
}

int main(int argc, char *argv[])
{
    subharminfo **subharminfs;
    accelobs obs;
    infodata idata;
    GSList *cands = NULL;
    Cmdline *cmd;

    accelsearch_CPU1(argc, argv, &subharminfs, &obs, &idata, &cmd);
    int too_large = accelsearch_GPU(&obs, subharminfs, &cands, cmd);
    accelsearch_CPU2(&cands, &obs, &idata, cmd);
    return 0;
}
