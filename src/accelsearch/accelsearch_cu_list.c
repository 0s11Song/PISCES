/*
 * PISCES acceleration search: Bounded DM input, GPU search and CPU2 output queue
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

#include "accel_gpu_refine.h"
#include <ctype.h>
#include <fftw3.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef _OPENMP
extern void set_openmp_numthreads(int numthreads);
#endif

#define ACCEL_SUBW_DEVICE_CAPACITY_LIST 12832

static int accel_w_tile_width_list(int fundamental_numws, int single_loop)
{
    const char *env;
    int max_tile = ACCEL_SUBW_DEVICE_CAPACITY_LIST / single_loop;
    int default_tile = (fundamental_numws >= 4 ? 4 : fundamental_numws);
    int value;

    if (fundamental_numws <= 1)
        return fundamental_numws;
    if (max_tile < 1)
        max_tile = 1;
    if (max_tile > fundamental_numws)
        max_tile = fundamental_numws;
    if (default_tile > max_tile)
        default_tile = max_tile;
    value = default_tile;
    env = getenv("ACCEL_W_TILE");
    if (env != NULL)
        value = atoi(env);
    if (value < 1)
        value = 1;
    if (value > max_tile)
        value = max_tile;
    return value;
}

static int accel_z_tile_width_list(int fundamental_numzs)
{
    const char *env;
    int value = 201;

    if (fundamental_numzs <= 1)
        return fundamental_numzs;
    env = getenv("ACCEL_Z_TILE");
    if (env != NULL)
        value = atoi(env);
    if (value < 1)
        value = 1;
    if (value > fundamental_numzs)
        value = fundamental_numzs;
    return value;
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
} KernelTemplateKey;

typedef struct
{
    KernelTemplateKey key;
    subharminfo **subharminfs;
    int numharmstages;
    int inmem;
} KernelTemplateState;

typedef enum
{
    REDNOISE_TASK_NONE = 0,
    REDNOISE_TASK_OVERWRITE_DAT,
    REDNOISE_TASK_WRITE_FROM_FFT
} RednoiseTaskKind;

typedef struct
{
    pthread_mutex_t mutex;
    pthread_mutex_t fftw_mutex;
    pthread_cond_t cond;
    int active_prefetch_jobs;
} FftWorkCoordinator;

#define ACCELSEARCH_CU_LIST_DEFAULT_NCPUS 2

typedef struct
{
    pthread_t thread;
    int launched;
    int loaded;
    int index;
    const char *input_path;
    RednoiseTaskKind rednoise_kind;
    Cmdline cmd_snapshot;
    char *argv_local[1];
    accelobs obs;
    infodata idata;
    double elapsed_s;
    FftWorkCoordinator *fft_coordinator;
} PrefetchJob;

typedef struct
{
    pthread_t thread;
    int launched;
    int count;
    PrefetchJob *items;
    const Cmdline *cmd;
    FftWorkCoordinator *fft_coordinator;
    double elapsed_s;
} DmWavePrefetchJob;

typedef struct
{
    const Cmdline *cmd;
    int manifest_index;
    FILE *file;
    char *line;
    size_t line_capacity;
} DmManifestReader;

typedef struct RednoiseTaskNode
{
    char *path;
    RednoiseTaskKind kind;
    float *buffer_base;
    float *fft_data;
    long long numdata;
    struct RednoiseTaskNode *next;
} RednoiseTaskNode;

typedef struct
{
    pthread_t thread;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    RednoiseTaskNode *head;
    RednoiseTaskNode *tail;
    int started;
    int stop;
    int timing;
    int tasks_completed;
    double total_s;
    FftWorkCoordinator *fft_coordinator;
} RednoiseWriter;

typedef struct
{
    GSList *cands;
    accelobs obs;
    infodata idata;
    Cmdline cmd_snapshot;
    RednoiseTaskKind rednoise_kind;
    char *input_path;
} Cpu2Job;

typedef struct
{
    pthread_t *threads;
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    Cpu2Job *jobs;
    RednoiseWriter *rednoise_writer;
    AccelCandExecutor *executor;
    int worker_count;
    int queue_capacity;
    int queue_head;
    int queue_tail;
    int queued_jobs;
    int running_jobs;
    int requested_ncpus;
    int reserve_ncpus;
    int cpu2_budget;
    int omp_threads;
    int candidate_workers;
    int started;
    int stop;
    int timing;
    int jobs_completed;
    double total_s;
    AccelCpu2Timing stages;
} Cpu2Worker;

extern void zapbirds(double lobin, double hibin, long numbins,
                     FILE *fftfile, fcomplex *fft, int constamp);
static void overwrite_dereddened_dat_inplace(const char *dat_path,
                                             float *buffer_base,
                                             float *fft_data,
                                             long long numdata);
static void enqueue_cpu2_job(Cpu2Worker *worker, const Cpu2Job *job);

static int accel_timing_enabled_main(void)
{
    static int initialized = 0;
    static int enabled = 0;

    if (!initialized)
    {
        const char *env = getenv("ACCEL_TIMING_DEBUG");
        enabled = (env != NULL && env[0] != '\0' && strcmp(env, "0") != 0);
        initialized = 1;
    }
    return enabled;
}

static double accel_wall_seconds_main(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1.0e-6;
}

static int accel_env_int_main(const char *name, int default_value,
                              int min_value, int max_value)
{
    const char *env = getenv(name);
    char *endptr = NULL;
    long value;

    if (env == NULL || env[0] == '\0')
        return default_value;

    value = strtol(env, &endptr, 10);
    if (endptr == env || *endptr != '\0')
        return default_value;
    if (value < min_value)
        value = min_value;
    if (value > max_value)
        value = max_value;
    return (int)value;
}

static int accel_env_is_set_main(const char *name)
{
    const char *env = getenv(name);

    return env != NULL && env[0] != '\0';
}

static int accel_clamp_int_main(int value, int min_value, int max_value)
{
    if (value < min_value)
        return min_value;
    if (value > max_value)
        return max_value;
    return value;
}

static int has_suffix(const char *path, const char *suffix)
{
    size_t path_len, suffix_len;

    path_len = strlen(path);
    suffix_len = strlen(suffix);
    if (path_len < suffix_len)
        return 0;
    return strcmp(path + path_len - suffix_len, suffix) == 0;
}

static int command_line_has_ncpus(int argc, char *argv[])
{
    int ii;

    for (ii = 1; ii < argc; ii++)
    {
        if (strcmp(argv[ii], "--") == 0)
            break;
        if (strcmp(argv[ii], "-ncpus") == 0)
            return 1;
    }
    return 0;
}

static int is_dat_input_path(const char *path)
{
    return has_suffix(path, ".dat") || has_suffix(path, ".sdat");
}

static char *dup_trimmed_line(const char *line)
{
    const char *start = line;
    const char *end = line + strlen(line);
    char *copy;
    size_t len;

    while (*start && isspace((unsigned char)*start))
        start++;
    while (end > start && isspace((unsigned char)end[-1]))
        end--;
    if (start == end || *start == '#')
        return NULL;

    len = (size_t)(end - start);
    copy = (char *)malloc(len + 1);
    if (copy == NULL)
    {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    memcpy(copy, start, len);
    copy[len] = '\0';
    return copy;
}

static char *read_next_dm_manifest_path(DmManifestReader *reader)
{
    for (;;)
    {
        if (reader->file == NULL)
        {
            if (reader->manifest_index >= reader->cmd->argc)
                return NULL;
            reader->file = chkfopen(
                reader->cmd->argv[reader->manifest_index++], "r");
        }
        if (getline(&reader->line, &reader->line_capacity,
                    reader->file) != -1)
        {
            char *path = dup_trimmed_line(reader->line);
            if (path != NULL)
                return path;
            continue;
        }
        fclose(reader->file);
        reader->file = NULL;
    }
}

static void close_dm_manifest_reader(DmManifestReader *reader)
{
    if (reader->file != NULL)
        fclose(reader->file);
    free(reader->line);
    memset(reader, 0, sizeof(*reader));
}

static int count_dm_manifest_paths(const Cmdline *cmd, unsigned long long *first_dat_bytes)
{
    DmManifestReader reader;
    char *path;
    int count = 0;

    memset(&reader, 0, sizeof(reader));
    reader.cmd = cmd;
    while ((path = read_next_dm_manifest_path(&reader)) != NULL)
    {
        if (!has_suffix(path, ".dat"))
        {
            fprintf(stderr,
                    "%s: -dmbatch > 1 accepts only .dat inputs: '%s'\n",
                    Program, path);
            free(path);
            close_dm_manifest_reader(&reader);
            return -1;
        }
        if (!count && first_dat_bytes)
        {
            struct stat file;
            if (!stat(path, &file) && file.st_size > 0)
                *first_dat_bytes = (unsigned long long)file.st_size;
        }
        count++;
        free(path);
    }
    close_dm_manifest_reader(&reader);
    return count;
}

static char **read_dm_wave_paths(DmManifestReader *reader, int capacity,
                                 int *count)
{
    char **paths = (char **)calloc((size_t)capacity, sizeof(char *));

    if (paths == NULL)
    {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    *count = 0;
    while (*count < capacity)
    {
        char *path = read_next_dm_manifest_path(reader);
        if (path == NULL)
            break;
        paths[(*count)++] = path;
    }
    return paths;
}

static void append_input_path(Cmdline *cmd, const char *path, int *capacity)
{
    char **new_paths;

    if (cmd->listnum == *capacity)
    {
        int new_capacity = (*capacity == 0) ? 16 : (*capacity * 2);
        new_paths = (char **)realloc(cmd->datalist, (size_t)new_capacity * sizeof(char *));
        if (new_paths == NULL)
        {
            perror("realloc");
            exit(EXIT_FAILURE);
        }
        cmd->datalist = new_paths;
        *capacity = new_capacity;
    }

    cmd->datalist[cmd->listnum] = (char *)malloc(strlen(path) + 1);
    if (cmd->datalist[cmd->listnum] == NULL)
    {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    strcpy(cmd->datalist[cmd->listnum], path);
    cmd->listnum++;
}

static void load_input_paths_from_list(Cmdline *cmd, const char *list_path, int *capacity)
{
    FILE *list_file;
    char *line = NULL;
    size_t line_cap = 0;
    ssize_t line_len;

    list_file = chkfopen((char *)list_path, "r");
    while ((line_len = getline(&line, &line_cap, list_file)) != -1)
    {
        char *trimmed;

        (void)line_len;
        trimmed = dup_trimmed_line(line);
        if (trimmed == NULL)
            continue;
        append_input_path(cmd, trimmed, capacity);
        free(trimmed);
    }
    free(line);
    fclose(list_file);
}

static void populate_input_paths(Cmdline *cmd)
{
    int capacity = 0;
    int ii;

    cmd->listnum = 0;
    cmd->datalist = NULL;
    if (cmd->listP)
    {
        for (ii = 0; ii < cmd->argc; ii++)
            load_input_paths_from_list(cmd, cmd->argv[ii], &capacity);
    }
    else
    {
        for (ii = 0; ii < cmd->argc; ii++)
            append_input_path(cmd, cmd->argv[ii], &capacity);
    }

    if (cmd->listnum == 0)
    {
        fprintf(stderr, "%s: no input files were found after expanding the list arguments\n",
                Program);
        exit(EXIT_FAILURE);
    }
}

static void free_input_paths(Cmdline *cmd)
{
    int ii;

    if (cmd->datalist != NULL)
    {
        for (ii = 0; ii < cmd->listnum; ii++)
            free(cmd->datalist[ii]);
    }
    free(cmd->datalist);
    cmd->datalist = NULL;
    cmd->listnum = 0;
}

static void apply_zaplist_if_requested(Cmdline *cmd, accelobs *obs)
{
    int ii;

    if (!(cmd->zaplistP && !obs->mmap_file && obs->fft))
        return;

    {
        int numbirds;
        double *bird_lobins, *bird_hibins, hibin;

        numbirds = get_birdies(cmd->zaplist, obs->T, cmd->baryv,
                               &bird_lobins, &bird_hibins);

        printf("Zapping them using a barycentric velocity of %.5gc.\n\n",
               cmd->baryv);
        hibin = obs->N / 2;
        for (ii = 0; ii < numbirds; ii++)
        {
            if (bird_lobins[ii] >= hibin)
                break;
            if (bird_hibins[ii] >= hibin)
                bird_hibins[ii] = hibin - 1;
            zapbirds(bird_lobins[ii], bird_hibins[ii], obs->numbins,
                     NULL, obs->fft, 0);
        }

        vect_free(bird_lobins);
        vect_free(bird_hibins);
    }
}

static void init_fft_work_coordinator(FftWorkCoordinator *coordinator)
{
    memset(coordinator, 0, sizeof(*coordinator));
    pthread_mutex_init(&coordinator->mutex, NULL);
    pthread_mutex_init(&coordinator->fftw_mutex, NULL);
    pthread_cond_init(&coordinator->cond, NULL);
}

static void destroy_fft_work_coordinator(FftWorkCoordinator *coordinator)
{
    pthread_cond_destroy(&coordinator->cond);
    pthread_mutex_destroy(&coordinator->fftw_mutex);
    pthread_mutex_destroy(&coordinator->mutex);
}

static void lock_fftw_work(FftWorkCoordinator *coordinator)
{
    if (coordinator != NULL)
        pthread_mutex_lock(&coordinator->fftw_mutex);
}

static void unlock_fftw_work(FftWorkCoordinator *coordinator)
{
    if (coordinator != NULL)
        pthread_mutex_unlock(&coordinator->fftw_mutex);
}

static void mark_prefetch_job_active(FftWorkCoordinator *coordinator)
{
    if (coordinator == NULL)
        return;

    pthread_mutex_lock(&coordinator->mutex);
    coordinator->active_prefetch_jobs++;
    pthread_mutex_unlock(&coordinator->mutex);
}

static void mark_prefetch_job_complete(FftWorkCoordinator *coordinator)
{
    if (coordinator == NULL)
        return;

    pthread_mutex_lock(&coordinator->mutex);
    coordinator->active_prefetch_jobs--;
    pthread_cond_broadcast(&coordinator->cond);
    pthread_mutex_unlock(&coordinator->mutex);
}

static void wait_for_prefetch_jobs_to_finish(FftWorkCoordinator *coordinator)
{
    if (coordinator == NULL)
        return;

    pthread_mutex_lock(&coordinator->mutex);
    while (coordinator->active_prefetch_jobs > 0)
        pthread_cond_wait(&coordinator->cond, &coordinator->mutex);
    pthread_mutex_unlock(&coordinator->mutex);
}

static KernelTemplateKey kernel_template_key_from_obs(const accelobs *obs)
{
    KernelTemplateKey key;

    key.valid = 1;
    key.numharmstages = obs->numharmstages;
    key.corr_uselen = obs->corr_uselen;
    key.fftlen = obs->fftlen;
    key.zhi = (int)obs->zhi;
    key.whi = (int)obs->whi;
    key.inmem = obs->inmem;
    return key;
}

static int kernel_template_key_equal(const KernelTemplateKey *lhs,
                                     const KernelTemplateKey *rhs)
{
    return lhs->valid == rhs->valid &&
           lhs->numharmstages == rhs->numharmstages &&
           lhs->corr_uselen == rhs->corr_uselen &&
           lhs->fftlen == rhs->fftlen &&
           lhs->zhi == rhs->zhi &&
           lhs->whi == rhs->whi &&
           lhs->inmem == rhs->inmem;
}

static void free_kernel_template_state(KernelTemplateState *state)
{
    accelobs obs_stub;

    if (state->subharminfs != NULL)
    {
        memset(&obs_stub, 0, sizeof(obs_stub));
        obs_stub.inmem = state->inmem;
        obs_stub.numharmstages = state->numharmstages;
        free_subharminfos(&obs_stub, state->subharminfs);
    }
    state->subharminfs = NULL;
    memset(&state->key, 0, sizeof(state->key));
    state->numharmstages = 0;
    state->inmem = 0;
}

static RednoiseTaskKind determine_rednoise_task_kind(const Cmdline *cmd,
                                                     const char *input_path)
{
    if (!cmd->rednoise_datP)
        return REDNOISE_TASK_NONE;
    if (is_dat_input_path(input_path))
    {
        if (has_suffix(input_path, ".dat"))
            return REDNOISE_TASK_OVERWRITE_DAT;
        fprintf(stderr,
                "%s: -rednoise-dat only supports '.dat' overwrite or '.fft' rednoise export in accelsearch_cu_list\n",
                Program);
        exit(EXIT_FAILURE);
    }
    if (has_suffix(input_path, ".fft"))
        return REDNOISE_TASK_WRITE_FROM_FFT;
    return REDNOISE_TASK_NONE;
}

static void *prefetch_job_main(void *arg)
{
    PrefetchJob *job = (PrefetchJob *)arg;
    double stage_start_s = accel_wall_seconds_main();

    memset(&job->obs, 0, sizeof(job->obs));
    memset(&job->idata, 0, sizeof(job->idata));
    lock_fftw_work(job->fft_coordinator);
    create_accelobs(&job->obs, &job->idata, &job->cmd_snapshot, 1);
    unlock_fftw_work(job->fft_coordinator);
    apply_zaplist_if_requested(&job->cmd_snapshot, &job->obs);
    mark_prefetch_job_complete(job->fft_coordinator);
    job->elapsed_s = accel_wall_seconds_main() - stage_start_s;
    job->loaded = 1;
    return NULL;
}

static void reset_prefetch_job(PrefetchJob *job)
{
    memset(job, 0, sizeof(*job));
}

static void launch_prefetch_job(PrefetchJob *job, const Cmdline *cmd,
                                const char *input_path, int index,
                                FftWorkCoordinator *fft_coordinator)
{
    reset_prefetch_job(job);
    job->index = index;
    job->input_path = input_path;
    job->rednoise_kind = determine_rednoise_task_kind(cmd, input_path);
    job->cmd_snapshot = *cmd;
    job->cmd_snapshot.rednoise_datP = 0;
    job->argv_local[0] = (char *)input_path;
    job->cmd_snapshot.argc = 1;
    job->cmd_snapshot.argv = job->argv_local;
    job->fft_coordinator = fft_coordinator;
    mark_prefetch_job_active(job->fft_coordinator);

    if (pthread_create(&job->thread, NULL, prefetch_job_main, job) != 0)
    {
        mark_prefetch_job_complete(job->fft_coordinator);
        perror("pthread_create");
        exit(EXIT_FAILURE);
    }
    job->launched = 1;
}

static void join_prefetch_job(PrefetchJob *job)
{
    if (!job->launched)
        return;
    if (pthread_join(job->thread, NULL) != 0)
    {
        perror("pthread_join");
        exit(EXIT_FAILURE);
    }
    job->launched = 0;
}

static void cleanup_prefetch_job(PrefetchJob *job)
{
    if (job->launched)
        join_prefetch_job(job);
    if (job->loaded)
    {
        free_accelobs_gpu_cache(&job->obs);
        free_accelobs(&job->obs);
        job->loaded = 0;
    }
    reset_prefetch_job(job);
}

static void *dm_wave_prefetch_main(void *arg)
{
    DmWavePrefetchJob *wave = (DmWavePrefetchJob *)arg;
    double start_s = accel_wall_seconds_main();

    for (int ii = 0; ii < wave->count; ii++)
    {
        PrefetchJob *item = &wave->items[ii];

        memset(&item->obs, 0, sizeof(item->obs));
        memset(&item->idata, 0, sizeof(item->idata));
        lock_fftw_work(wave->fft_coordinator);
        create_accelobs(&item->obs, &item->idata, &item->cmd_snapshot, 1);
        unlock_fftw_work(wave->fft_coordinator);
        apply_zaplist_if_requested(&item->cmd_snapshot, &item->obs);
        item->loaded = 1;
    }
    wave->elapsed_s = accel_wall_seconds_main() - start_s;
    mark_prefetch_job_complete(wave->fft_coordinator);
    return NULL;
}

static void launch_dm_wave_prefetch(DmWavePrefetchJob *wave,
                                    const Cmdline *cmd,
                                    char **paths, int first, int count,
                                    FftWorkCoordinator *fft_coordinator)
{
    memset(wave, 0, sizeof(*wave));
    wave->count = count;
    wave->cmd = cmd;
    wave->fft_coordinator = fft_coordinator;
    wave->items = (PrefetchJob *)calloc((size_t)count, sizeof(PrefetchJob));
    if (wave->items == NULL)
    {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    for (int ii = 0; ii < count; ii++)
    {
        PrefetchJob *item = &wave->items[ii];
        item->index = first + ii;
        item->input_path = paths[ii];
        item->rednoise_kind = determine_rednoise_task_kind(cmd, item->input_path);
        item->cmd_snapshot = *cmd;
        item->cmd_snapshot.rednoise_datP = 0;
        item->argv_local[0] = (char *)item->input_path;
        item->cmd_snapshot.argc = 1;
        item->cmd_snapshot.argv = item->argv_local;
        item->fft_coordinator = fft_coordinator;
    }
    mark_prefetch_job_active(fft_coordinator);
    if (pthread_create(&wave->thread, NULL, dm_wave_prefetch_main, wave) != 0)
    {
        mark_prefetch_job_complete(fft_coordinator);
        perror("pthread_create");
        exit(EXIT_FAILURE);
    }
    wave->launched = 1;
}

static void join_dm_wave_prefetch(DmWavePrefetchJob *wave)
{
    if (!wave->launched)
        return;
    if (pthread_join(wave->thread, NULL) != 0)
    {
        perror("pthread_join");
        exit(EXIT_FAILURE);
    }
    wave->launched = 0;
}

static void cleanup_dm_wave_prefetch(DmWavePrefetchJob *wave)
{
    join_dm_wave_prefetch(wave);
    for (int ii = 0; ii < wave->count; ii++)
    {
        const char *input_path = wave->items[ii].input_path;
        cleanup_prefetch_job(&wave->items[ii]);
        free((void *)input_path);
    }
    free(wave->items);
    memset(wave, 0, sizeof(*wave));
}

static int detach_dereddened_dat_buffer(accelobs *obs, float **buffer_base,
                                        float **fft_data, long long *numdata)
{
    float *data;

    if (obs->dereddened_fft != NULL)
    {
        data = obs->dereddened_fft;
        *fft_data = data;
        *buffer_base = data - ACCEL_PADDING;
        *numdata = obs->dereddened_fft_len;
        obs->dereddened_fft = NULL;
        obs->dereddened_fft_len = 0;
        return 1;
    }

    if (!obs->dat_input || obs->fft == NULL)
        return 0;

    data = (float *)obs->fft;
    *fft_data = data;
    *buffer_base = data - ACCEL_PADDING;
    *numdata = obs->numbins * 2;
    obs->fft = NULL;
    return 1;
}

static int ensure_kernel_templates(KernelTemplateState *state, accelobs *obs,
                                   FftWorkCoordinator *fft_coordinator)
{
    KernelTemplateKey next_key = kernel_template_key_from_obs(obs);
    int single_loop = 1 << (obs->numharmstages - 1);
    int w_tile_width = obs->numw
                           ? accel_w_tile_width_list(obs->numw, single_loop)
                           : obs->numw;
    int z_tile_width = accel_z_tile_width_list(obs->numz);
    int lazy_param_tiling = (obs->numw && w_tile_width < obs->numw) ||
                            (z_tile_width < obs->numz);

    if (kernel_template_key_equal(&state->key, &next_key) &&
        ((lazy_param_tiling && state->subharminfs == NULL) ||
         (!lazy_param_tiling && state->subharminfs != NULL)))
        return 0;

    free_kernel_template_state(state);
    state->key = next_key;
    state->numharmstages = obs->numharmstages;
    state->inmem = obs->inmem;
    if (lazy_param_tiling)
    {
        printf("\nDeferring correlation kernels to GPU parameter tiles "
               "(%d of %d z planes, %d of %d w planes per tile).\n",
               z_tile_width, obs->numz, w_tile_width, obs->numw);
        return 1;
    }
    printf("\nGenerating correlation kernels:\n");
    lock_fftw_work(fft_coordinator);
    state->subharminfs = create_subharminfos(obs);
    unlock_fftw_work(fft_coordinator);
    return 1;
}

static int dm_wave_layout_equal(const accelobs *lhs, const accelobs *rhs)
{
    KernelTemplateKey lhs_key = kernel_template_key_from_obs(lhs);
    KernelTemplateKey rhs_key = kernel_template_key_from_obs(rhs);

    return kernel_template_key_equal(&lhs_key, &rhs_key) &&
           lhs->N == rhs->N && lhs->numbins == rhs->numbins &&
           lhs->lobin == rhs->lobin && lhs->highestbin == rhs->highestbin &&
           lhs->rlo == rhs->rlo && lhs->zhi == rhs->zhi &&
           lhs->zlo == rhs->zlo && lhs->whi == rhs->whi &&
           lhs->wlo == rhs->wlo && lhs->T == rhs->T &&
           lhs->nph == rhs->nph && lhs->norm_type == rhs->norm_type;
}

static int run_dm_wave_list(Cmdline *cmd, KernelTemplateState *template_state,
                            Cpu2Worker *cpu2_worker,
                            FftWorkCoordinator *fft_coordinator,
                            int timing, double *cpu1_s,
                            double *prefetch_wait_s, double *gpu_s, double *gpu_refine_s,
                            int *template_builds, int *template_reuses,
                            int *processed_files)
{
    DmWavePrefetchJob waves[2];
    DmManifestReader reader;
    char **paths;
    accelobs reference_layout;
    int current_slot = 0;
    int first = 0;
    int count;
    int have_reference_layout = 0;

    memset(waves, 0, sizeof(waves));
    memset(&reader, 0, sizeof(reader));
    reader.cmd = cmd;
    paths = read_dm_wave_paths(&reader, cmd->dmbatch, &count);
    launch_dm_wave_prefetch(&waves[0], cmd, paths, 0, count,
                            fft_coordinator);
    free(paths);

    while (first < cmd->listnum)
    {
        DmWavePrefetchJob *current = &waves[current_slot];
        DmWavePrefetchJob *next = &waves[current_slot ^ 1];
        GSList **cands;
        int *too_large;
        accelobs *obs_list;
        int next_first = first + current->count;

        if (timing)
        {
            double stage_start_s = accel_wall_seconds_main();
            join_dm_wave_prefetch(current);
            *prefetch_wait_s += accel_wall_seconds_main() - stage_start_s;
            *cpu1_s += current->elapsed_s;
        }
        else
        {
            join_dm_wave_prefetch(current);
        }

        if (!have_reference_layout)
        {
            reference_layout = current->items[0].obs;
            have_reference_layout = 1;
        }
        for (int ii = 0; ii < current->count; ii++)
        {
            if (!dm_wave_layout_equal(&reference_layout,
                                      &current->items[ii].obs))
            {
                fprintf(stderr,
                        "%s: incompatible search layout in DM GPU wave at '%s'\n",
                        Program, current->items[ii].input_path);
                cleanup_dm_wave_prefetch(current);
                close_dm_manifest_reader(&reader);
                return 1;
            }
        }

        if (timing)
        {
            double stage_start_s = accel_wall_seconds_main();
            if (ensure_kernel_templates(template_state, &current->items[0].obs,
                                        fft_coordinator))
                (*template_builds)++;
            else
                (*template_reuses)++;
            double elapsed_s = accel_wall_seconds_main() - stage_start_s;
            *cpu1_s += elapsed_s;
        }
        else if (ensure_kernel_templates(template_state,
                                         &current->items[0].obs,
                                         fft_coordinator))
        {
            (*template_builds)++;
        }
        else
        {
            (*template_reuses)++;
        }

        /* Prioritize the template needed to launch the current GPU wave.
         * Starting prefetch earlier can hold the FFTW lock for an entire
         * later wave, leaving the GPU idle. */
        if (next_first < cmd->listnum)
        {
            paths = read_dm_wave_paths(&reader, cmd->dmbatch, &count);
            launch_dm_wave_prefetch(next, cmd, paths, next_first, count,
                                    fft_coordinator);
            free(paths);
        }

        cands = (GSList **)calloc((size_t)current->count, sizeof(GSList *));
        too_large = (int *)calloc((size_t)current->count, sizeof(int));
        obs_list = (accelobs *)calloc((size_t)current->count, sizeof(accelobs));
        if (cands == NULL || too_large == NULL || obs_list == NULL)
        {
            perror("calloc");
            exit(EXIT_FAILURE);
        }
        for (int ii = 0; ii < current->count; ii++)
            obs_list[ii] = current->items[ii].obs;

        double gpu_start_s = timing ? accel_wall_seconds_main() : 0.0;
        if (accelsearch_GPU_z0_many(obs_list, current->count,
                                  template_state->subharminfs, cands, too_large, cmd))
            too_large[0] = 1;
        for (int ii = 0; ii < current->count; ii++)
            current->items[ii].obs = obs_list[ii];

        for (int ii = 0; ii < current->count; ii++)
        {
            if (too_large[ii])
            {
                fprintf(stderr,
                        "%s: DM GPU wave failed before CPU2 candidate output\n",
                        Program);
                for (int jj = 0; jj < current->count; jj++)
                {
                    if (cands[jj] != NULL)
                    {
                        g_slist_foreach(cands[jj], free_accelcand, NULL);
                        g_slist_free(cands[jj]);
                    }
                }
                free(obs_list);
                free(cands);
                free(too_large);
                cleanup_dm_wave_prefetch(current);
                cleanup_dm_wave_prefetch(next);
                close_dm_manifest_reader(&reader);
                return 1;
            }
        }

        if (cmd->gpu_refine)
        {
            double refine_start_s = timing ? accel_wall_seconds_main() : 0.0;
            if (cmd->zmax)
                for (int ii = 0; ii < current->count; ii++)
                    accelsearch_CPU2_trim_candidates(&cands[ii], cmd, NULL);
            accel_gpu_refine_prepare(obs_list, current->count, cands);
            if (timing)
                *gpu_refine_s += accel_wall_seconds_main() - refine_start_s;
            for (int ii = 0; ii < current->count; ii++)
            {
                free_accelobs_gpu_cache(&obs_list[ii]);
                current->items[ii].obs.fft_gpu = NULL;
            }
        }
        if (timing)
            *gpu_s += accel_wall_seconds_main() - gpu_start_s;
        free(obs_list);

        for (int ii = 0; ii < current->count; ii++)
        {
            PrefetchJob *item = &current->items[ii];
            Cpu2Job cpu2_job;

            printf("Processing '%s' (%d/%d)\n\n", item->input_path,
                   item->index + 1, cmd->listnum);
            memset(&cpu2_job, 0, sizeof(cpu2_job));
            cpu2_job.cands = cands[ii];
            cpu2_job.obs = item->obs;
            cpu2_job.idata = item->idata;
            cpu2_job.cmd_snapshot = *cmd;
            cpu2_job.cmd_snapshot.ncpus = cpu2_worker->omp_threads;
            cpu2_job.rednoise_kind = item->rednoise_kind;
            cpu2_job.input_path = strdup(item->input_path);
            enqueue_cpu2_job(cpu2_worker, &cpu2_job);
            item->loaded = 0;
            memset(&item->obs, 0, sizeof(item->obs));
            memset(&item->idata, 0, sizeof(item->idata));
            (*processed_files)++;
        }
        free(cands);
        free(too_large);
        cleanup_dm_wave_prefetch(current);
        first = next_first;
        current_slot ^= 1;
    }
    close_dm_manifest_reader(&reader);
    return 0;
}

static void *rednoise_writer_main(void *arg)
{
    RednoiseWriter *writer = (RednoiseWriter *)arg;

    for (;;)
    {
        RednoiseTaskNode *task = NULL;

        pthread_mutex_lock(&writer->mutex);
        while (writer->head == NULL && !writer->stop)
            pthread_cond_wait(&writer->cond, &writer->mutex);
        if (writer->head != NULL)
        {
            task = writer->head;
            writer->head = task->next;
            if (writer->head == NULL)
                writer->tail = NULL;
        }
        else if (writer->stop)
        {
            pthread_mutex_unlock(&writer->mutex);
            break;
        }
        pthread_mutex_unlock(&writer->mutex);

        if (task != NULL)
        {
            double stage_start_s = 0.0;
            if (writer->timing)
                stage_start_s = accel_wall_seconds_main();

            if (task->kind == REDNOISE_TASK_OVERWRITE_DAT)
            {
                wait_for_prefetch_jobs_to_finish(writer->fft_coordinator);
                overwrite_dereddened_dat_inplace(task->path, task->buffer_base,
                                                 task->fft_data, task->numdata);
            }
            else if (task->kind == REDNOISE_TASK_WRITE_FROM_FFT)
            {
                wait_for_prefetch_jobs_to_finish(writer->fft_coordinator);
                write_rednoise_dat_from_fft_path(task->path);
            }

            if (writer->timing)
                writer->total_s += accel_wall_seconds_main() - stage_start_s;
            writer->tasks_completed++;
            free(task->path);
            free(task);
        }
    }

    return NULL;
}

static void init_rednoise_writer(RednoiseWriter *writer, int timing,
                                 FftWorkCoordinator *fft_coordinator)
{
    memset(writer, 0, sizeof(*writer));
    writer->timing = timing;
    writer->fft_coordinator = fft_coordinator;
    pthread_mutex_init(&writer->mutex, NULL);
    pthread_cond_init(&writer->cond, NULL);
    if (pthread_create(&writer->thread, NULL, rednoise_writer_main, writer) != 0)
    {
        perror("pthread_create");
        exit(EXIT_FAILURE);
    }
    writer->started = 1;
}

static void enqueue_rednoise_task(RednoiseWriter *writer, RednoiseTaskKind kind,
                                  const char *path, float *buffer_base,
                                  float *fft_data, long long numdata)
{
    RednoiseTaskNode *task;

    if (!writer->started || kind == REDNOISE_TASK_NONE)
    {
        if (buffer_base != NULL)
            vect_free(buffer_base);
        return;
    }

    task = (RednoiseTaskNode *)calloc(1, sizeof(*task));
    if (task == NULL)
    {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    task->path = (char *)malloc(strlen(path) + 1);
    if (task->path == NULL)
    {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    strcpy(task->path, path);
    task->kind = kind;
    task->buffer_base = buffer_base;
    task->fft_data = fft_data;
    task->numdata = numdata;

    pthread_mutex_lock(&writer->mutex);
    if (writer->tail != NULL)
        writer->tail->next = task;
    else
        writer->head = task;
    writer->tail = task;
    pthread_cond_signal(&writer->cond);
    pthread_mutex_unlock(&writer->mutex);
}

static void drain_rednoise_writer(RednoiseWriter *writer)
{
    if (!writer->started)
        return;

    pthread_mutex_lock(&writer->mutex);
    writer->stop = 1;
    pthread_cond_signal(&writer->cond);
    pthread_mutex_unlock(&writer->mutex);

    if (pthread_join(writer->thread, NULL) != 0)
    {
        perror("pthread_join");
        exit(EXIT_FAILURE);
    }
    writer->started = 0;
    pthread_cond_destroy(&writer->cond);
    pthread_mutex_destroy(&writer->mutex);
}

static void *cpu2_worker_main(void *arg)
{
    Cpu2Worker *worker = (Cpu2Worker *)arg;

    for (;;)
    {
        Cpu2Job job;
        float *rednoise_buffer_base = NULL;
        float *rednoise_fft_data = NULL;
        long long rednoise_numdata = 0;
        double stage_start_s = 0.0;
        AccelCpu2Timing stages = {0};

        pthread_mutex_lock(&worker->mutex);
        while (worker->queued_jobs == 0 && !worker->stop)
            pthread_cond_wait(&worker->cond, &worker->mutex);
        if (worker->queued_jobs == 0 && worker->stop)
        {
            pthread_mutex_unlock(&worker->mutex);
            break;
        }
        job = worker->jobs[worker->queue_head];
        memset(&worker->jobs[worker->queue_head], 0, sizeof(worker->jobs[worker->queue_head]));
        worker->queue_head = (worker->queue_head + 1) % worker->queue_capacity;
        worker->queued_jobs--;
        worker->running_jobs++;
        pthread_cond_broadcast(&worker->cond);
        pthread_mutex_unlock(&worker->mutex);

        if (worker->timing)
            stage_start_s = accel_wall_seconds_main();

        job.cmd_snapshot.ncpus = worker->omp_threads;
        if (job.cmd_snapshot.gpu_refine && job.cmd_snapshot.zmax)
            accelsearch_CPU2_trimmed_nocleanup_timed(&job.cands, &job.obs, &job.idata,
                                                     &job.cmd_snapshot,
                                                     worker->executor,
                                                     worker->timing ? &stages : NULL);
        else
            accelsearch_CPU2_nocleanup_timed(&job.cands, &job.obs, &job.idata,
                                             &job.cmd_snapshot,
                                             worker->executor,
                                             worker->timing ? &stages : NULL);
        job.cands = NULL;
        if (job.cmd_snapshot.gpu_refine)
            accel_gpu_refine_release_fft(job.obs.fft);

        if (job.rednoise_kind == REDNOISE_TASK_OVERWRITE_DAT)
            (void)detach_dereddened_dat_buffer(&job.obs,
                                               &rednoise_buffer_base,
                                               &rednoise_fft_data,
                                               &rednoise_numdata);
        free_accelobs_gpu_cache(&job.obs);
        free_accelobs(&job.obs);
        enqueue_rednoise_task(worker->rednoise_writer, job.rednoise_kind,
                              job.input_path, rednoise_buffer_base,
                              rednoise_fft_data, rednoise_numdata);
        free(job.input_path);

        pthread_mutex_lock(&worker->mutex);
        if (worker->timing)
        {
            worker->total_s += accel_wall_seconds_main() - stage_start_s;
            worker->stages.sort_s += stages.sort_s;
            worker->stages.harmonic_s += stages.harmonic_s;
            worker->stages.optimize_s += stages.optimize_s;
            worker->stages.props_s += stages.props_s;
            worker->stages.output_s += stages.output_s;
        }
        worker->jobs_completed++;
        worker->running_jobs--;
        pthread_cond_broadcast(&worker->cond);
        pthread_mutex_unlock(&worker->mutex);
    }

    return NULL;
}

static void derive_rednoise_cpu2_budget(int requested_ncpus,
                                        int *reserve_ncpus,
                                        int *cpu2_budget)
{
    if (requested_ncpus < 1)
        requested_ncpus = 1;

    *reserve_ncpus = accel_clamp_int_main(requested_ncpus / 5, 2, 6);
    if (*reserve_ncpus >= requested_ncpus)
        *reserve_ncpus = requested_ncpus - 1;
    if (*reserve_ncpus < 0)
        *reserve_ncpus = 0;

    *cpu2_budget = requested_ncpus - *reserve_ncpus;
    if (*cpu2_budget < 1)
        *cpu2_budget = 1;
}

static int choose_cpu2_worker_count(int requested_ncpus, int use_rednoise_budget,
                                    int dm_batch,
                                    int *reserve_ncpus, int *cpu2_budget)
{
    int default_workers;

    if (requested_ncpus < 1)
        requested_ncpus = 1;

    if (use_rednoise_budget)
    {
        derive_rednoise_cpu2_budget(requested_ncpus, reserve_ncpus,
                                    cpu2_budget);
        if (*cpu2_budget >= 3)
            default_workers = 3;
        else if (*cpu2_budget == 2)
            default_workers = 2;
        else
            default_workers = 1;
    }
    else if (dm_batch > 1)
    {
        *reserve_ncpus = 0;
        *cpu2_budget = requested_ncpus;
        default_workers = requested_ncpus / 2;
        if (default_workers < 1)
            default_workers = 1;
        if (default_workers > dm_batch)
            default_workers = dm_batch;
    }
    else
    {
        *reserve_ncpus = 0;
        *cpu2_budget = requested_ncpus;
        default_workers = (requested_ncpus >= 8) ? 2 : 1;
    }

    return accel_env_int_main("ACCEL_CPU2_WORKERS", default_workers,
                              1, requested_ncpus);
}

static int choose_cpu2_omp_threads(int requested_ncpus, int worker_count,
                                   int cpu2_budget, int use_rednoise_budget)
{
    int default_threads;
    int max_threads;

    if (requested_ncpus < 1)
        requested_ncpus = 1;
    if (worker_count < 1)
        worker_count = 1;

    if (use_rednoise_budget)
    {
        default_threads = cpu2_budget / worker_count;
        if (default_threads < 1)
            default_threads = 1;
        max_threads = requested_ncpus;
    }
    else
    {
        max_threads = requested_ncpus / worker_count;
        if (max_threads < 1)
            max_threads = 1;
        default_threads = max_threads;
    }

    return accel_env_int_main("ACCEL_CPU2_OMP_THREADS", default_threads,
                              1, max_threads);
}

static int choose_cpu2_queue_capacity(int worker_count, int use_rednoise_budget)
{
    if (worker_count < 1)
        worker_count = 1;

    if (use_rednoise_budget && accel_env_is_set_main("ACCEL_CPU2_QUEUE"))
        return accel_env_int_main("ACCEL_CPU2_QUEUE", worker_count, 1, 64);

    return accel_env_int_main("ACCEL_CPU2_QUEUE", worker_count,
                              worker_count, 64);
}

static void init_cpu2_worker(Cpu2Worker *worker, int timing,
                             RednoiseWriter *rednoise_writer,
                             int requested_ncpus,
                             int use_rednoise_budget, int dm_batch)
{
    int ii;

    memset(worker, 0, sizeof(*worker));
    worker->timing = timing;
    worker->rednoise_writer = rednoise_writer;
    worker->requested_ncpus = (requested_ncpus < 1) ? 1 : requested_ncpus;
    worker->worker_count = choose_cpu2_worker_count(
        worker->requested_ncpus, use_rednoise_budget, dm_batch,
        &worker->reserve_ncpus, &worker->cpu2_budget);
    worker->omp_threads = choose_cpu2_omp_threads(
        worker->requested_ncpus, worker->worker_count,
        worker->cpu2_budget, use_rednoise_budget);
    worker->queue_capacity = choose_cpu2_queue_capacity(
        worker->worker_count, use_rednoise_budget);
    if (dm_batch > 1)
    {
        worker->candidate_workers = worker->cpu2_budget;
        worker->executor = create_accelcand_executor(worker->cpu2_budget);
    }
    worker->threads = (pthread_t *)calloc((size_t)worker->worker_count,
                                          sizeof(pthread_t));
    worker->jobs = (Cpu2Job *)calloc((size_t)worker->queue_capacity,
                                     sizeof(Cpu2Job));
    if (worker->threads == NULL || worker->jobs == NULL)
    {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    pthread_mutex_init(&worker->mutex, NULL);
    pthread_cond_init(&worker->cond, NULL);

    for (ii = 0; ii < worker->worker_count; ii++)
    {
        if (pthread_create(&worker->threads[ii], NULL,
                           cpu2_worker_main, worker) != 0)
        {
            perror("pthread_create");
            exit(EXIT_FAILURE);
        }
    }
    worker->started = 1;
    if (timing)
        fprintf(stderr,
                "[accel_timing] requested_ncpus=%d reserve_ncpus=%d cpu2_budget=%d cpu2_workers=%d cpu2_omp_threads=%d candidate_workers=%d cpu2_queue=%d\n",
                worker->requested_ncpus, worker->reserve_ncpus,
                worker->cpu2_budget, worker->worker_count, worker->omp_threads,
                worker->candidate_workers,
                worker->queue_capacity);
}

static void enqueue_cpu2_job(Cpu2Worker *worker, const Cpu2Job *job)
{
    pthread_mutex_lock(&worker->mutex);
    while (worker->queued_jobs >= worker->queue_capacity)
        pthread_cond_wait(&worker->cond, &worker->mutex);
    worker->jobs[worker->queue_tail] = *job;
    worker->queue_tail = (worker->queue_tail + 1) % worker->queue_capacity;
    worker->queued_jobs++;
    pthread_cond_signal(&worker->cond);
    pthread_mutex_unlock(&worker->mutex);
}

static void drain_cpu2_worker(Cpu2Worker *worker)
{
    if (!worker->started)
        return;

    pthread_mutex_lock(&worker->mutex);
    while (worker->queued_jobs > 0 || worker->running_jobs > 0)
        pthread_cond_wait(&worker->cond, &worker->mutex);
    pthread_mutex_unlock(&worker->mutex);
}

static void destroy_cpu2_worker(Cpu2Worker *worker)
{
    int ii;

    if (!worker->started)
        return;

    drain_cpu2_worker(worker);
    pthread_mutex_lock(&worker->mutex);
    worker->stop = 1;
    pthread_cond_broadcast(&worker->cond);
    pthread_mutex_unlock(&worker->mutex);

    for (ii = 0; ii < worker->worker_count; ii++)
    {
        if (pthread_join(worker->threads[ii], NULL) != 0)
        {
            perror("pthread_join");
            exit(EXIT_FAILURE);
        }
    }
    if (worker->executor)
    {
        destroy_accelcand_executor(worker->executor);
        worker->executor = NULL;
    }
    worker->started = 0;
    pthread_cond_destroy(&worker->cond);
    pthread_mutex_destroy(&worker->mutex);
    free(worker->threads);
    free(worker->jobs);
    worker->threads = NULL;
    worker->jobs = NULL;
}

static void overwrite_dereddened_dat_inplace_legacy(const char *dat_path)
{
    FILE *datfile;
    long long filelen;
    float *data;

    if (!has_suffix(dat_path, ".dat"))
    {
        fprintf(stderr,
                "%s: -rednoise-dat currently supports overwriting only '.dat' inputs in accelsearch_cu_list\n",
                Program);
        exit(EXIT_FAILURE);
    }

    datfile = chkfopen((char *)dat_path, "rb");
    filelen = chkfilelen(datfile, sizeof(float));
    data = gen_fvect(filelen);

    printf("Overwriting de-reddened time series to '%s'...", dat_path);
    fflush(NULL);
    chkfread(data, sizeof(float), filelen, datfile);
    fclose(datfile);

    accel_realfft_threadsafe(data, filelen, -1);
    deredden((fcomplex *)data, filelen / 2 + 1, 6, 200, 0.5, filelen);
    accel_realfft_threadsafe(data, filelen, 1);

    datfile = chkfopen((char *)dat_path, "wb");
    chkfwrite(data, sizeof(float), filelen, datfile);
    fclose(datfile);
    vect_free(data);
    printf("done.\n");
}

static void overwrite_dereddened_dat_inplace(const char *dat_path,
                                             float *buffer_base,
                                             float *fft_data,
                                             long long numdata)
{
    FILE *datfile;

    if (buffer_base == NULL || fft_data == NULL || numdata <= 0)
    {
        overwrite_dereddened_dat_inplace_legacy(dat_path);
        return;
    }

    if (!has_suffix(dat_path, ".dat"))
    {
        fprintf(stderr,
                "%s: -rednoise-dat currently supports overwriting only '.dat' inputs in accelsearch_cu_list\n",
                Program);
        exit(EXIT_FAILURE);
    }

    printf("Overwriting de-reddened time series to '%s'...", dat_path);
    fflush(NULL);
    accel_realfft_threadsafe(fft_data, numdata, 1);

    datfile = chkfopen((char *)dat_path, "wb");
    chkfwrite(fft_data, sizeof(float), numdata, datfile);
    fclose(datfile);
    vect_free(buffer_base);
    printf("done.\n");
}

/* Publish the plans from a completed reference search for subsequent runs. */
static int save_fftw_wisdom(const char *path)
{
    char *temporary = g_strdup_printf("%s.XXXXXX", path);
    int fd = mkstemp(temporary);
    int saved = 0;
    if (fd >= 0)
    {
        FILE *file = fdopen(fd, "w");
        if (file != NULL)
        {
            fftwf_export_wisdom_to_file(file);
            int write_failed = ferror(file);
            if (fclose(file) == 0 && !write_failed)
                saved = rename(temporary, path) == 0;
        }
        else
            close(fd);
    }
    if (!saved)
    {
        fprintf(stderr, "Could not save PISCES_FFTW_WISDOM_OUT: ");
        perror(path);
        if (fd >= 0)
            unlink(temporary);
    }
    g_free(temporary);
    return !saved;
}

int main(int argc, char *argv[])
{
    Cmdline *cmd;
    KernelTemplateState template_state;
    RednoiseWriter writer;
    Cpu2Worker cpu2_worker;
    FftWorkCoordinator fft_coordinator;
    PrefetchJob jobs[2];
    int timing = accel_timing_enabled_main();
    double total_start_s = 0.0;
    double load_s = 0.0;
    double cpu1_s = 0.0;
    double prefetch_wait_s = 0.0;
    double gpu_s = 0.0;
    double gpu_refine_s = 0.0;
    double cpu2_s = 0.0;
    double rednoise_write_s = 0.0;
    int template_builds = 0;
    int template_reuses = 0;
    int processed_files = 0;
    int exit_code = 0;
    int current_slot = 0;
    int explicit_ncpus;
    int ii;

    memset(&template_state, 0, sizeof(template_state));
    memset(&writer, 0, sizeof(writer));
    memset(&cpu2_worker, 0, sizeof(cpu2_worker));
    memset(jobs, 0, sizeof(jobs));
    init_fft_work_coordinator(&fft_coordinator);

    if (argc == 1)
    {
        Program = argv[0];
        printf("\n");
        usage();
        destroy_fft_work_coordinator(&fft_coordinator);
        return 1;
    }

    if (timing)
        total_start_s = accel_wall_seconds_main();

    explicit_ncpus = command_line_has_ncpus(argc, argv);
    cmd = parseCmdline(argc, argv);
    /* Import the reference run's plans before any worker uses FFTW. */
    const char *wisdom_in = getenv("PISCES_FFTW_WISDOM");
    if (wisdom_in && wisdom_in[0] && !fftwf_import_wisdom_from_filename(wisdom_in))
    {
        fprintf(stderr, "Could not read PISCES_FFTW_WISDOM '%s' with the current FFTW library.\n",
                wisdom_in);
        destroy_fft_work_coordinator(&fft_coordinator);
        return 1;
    }
    if (!explicit_ncpus)
        cmd->ncpus = ACCELSEARCH_CU_LIST_DEFAULT_NCPUS;
#ifdef _OPENMP
    if (cmd->ncpus > 1)
        set_openmp_numthreads(cmd->ncpus);
#endif
    cmd->keep_subharminfs = 1;

    if (cmd->gpu_refine && (!cmd->listP || cmd->wmax ||
                           cmd->noharmpolishP || cmd->numharm < 16))
    {
        fprintf(stderr, "%s: -gpu-refine requires -list, wmax=0 and joint 16 or 32 harmonic polishing\n",
                Program);
        exit_code = 1;
        goto cleanup;
    }
    /* Keep the existing automatic DM wave for z=0 only. Acceleration
     * search defaults to one DM, retaining its optimized coarse path. */
    const int auto_dm_batch = cmd->gpu_refine && !cmd->zmax && !cmd->dmbatchP;

    if (cmd->dmbatch > 1 && (!cmd->listP || cmd->wmax != 0))
    {
        fprintf(stderr,
                "%s: -dmbatch > 1 requires -list and -wmax 0\n",
                Program);
        exit_code = 1;
        goto cleanup;
    }

    if (cmd->dmbatch > 1 || auto_dm_batch)
    {
        unsigned long long first_dat_bytes = 0;
        cmd->listnum = count_dm_manifest_paths(cmd, auto_dm_batch ? &first_dat_bytes : NULL);
        if (cmd->listnum <= 0)
        {
            if (cmd->listnum == 0)
                fprintf(stderr, "%s: DM GPU wave manifest is empty\n", Program);
            exit_code = 1;
            goto cleanup;
        }
        if (auto_dm_batch)
        {
            const int pad = cmd->pad > 1 ? cmd->pad : 1;
            cmd->dmbatch = accel_gpu_refine_dm_batch(first_dat_bytes * pad);
            if (cmd->dmbatch == 1)
            {
                cmd->gpu_refine = 0;
                printf("[accel_refine] FFT too large for an automatic wave; using CPU refinement\n");
            }
        }
    }
    if (cmd->gpu_refine)
        printf("[accel_refine] mixed GPU/CPU refinement, DM batch=%d\n", cmd->dmbatch);
    if (cmd->dmbatch == 1)
    {
        double stage_start_s = timing ? accel_wall_seconds_main() : 0.0;
        populate_input_paths(cmd);
        if (timing)
            load_s += accel_wall_seconds_main() - stage_start_s;
    }

    if (cmd->rednoise_datP)
        init_rednoise_writer(&writer, timing, &fft_coordinator);
    init_cpu2_worker(&cpu2_worker, timing, &writer, cmd->ncpus,
                     cmd->rednoise_datP, cmd->dmbatch);

    if (cmd->dmbatch > 1)
    {
        exit_code = run_dm_wave_list(
            cmd, &template_state, &cpu2_worker, &fft_coordinator, timing,
            &cpu1_s, &prefetch_wait_s, &gpu_s, &gpu_refine_s, &template_builds,
            &template_reuses, &processed_files);
        goto cleanup;
    }

    launch_prefetch_job(&jobs[current_slot], cmd, cmd->datalist[0], 0,
                        &fft_coordinator);

    for (ii = 0; ii < cmd->listnum; ii++)
    {
        PrefetchJob *current = &jobs[current_slot];
        PrefetchJob *next = &jobs[current_slot ^ 1];
        GSList *cands = NULL;
        int too_large;

        if (timing)
        {
            double stage_start_s = accel_wall_seconds_main();
            join_prefetch_job(current);
            prefetch_wait_s += accel_wall_seconds_main() - stage_start_s;
            cpu1_s += current->elapsed_s;
        }
        else
        {
            join_prefetch_job(current);
        }

        printf("Processing '%s' (%d/%d)\n\n", current->input_path, ii + 1, cmd->listnum);

        if (timing)
        {
            double stage_start_s = accel_wall_seconds_main();
            if (ensure_kernel_templates(&template_state, &current->obs,
                                        &fft_coordinator))
                template_builds++;
            else
                template_reuses++;
            double elapsed_s = accel_wall_seconds_main() - stage_start_s;
            cpu1_s += elapsed_s;
        }
        else
        {
            if (ensure_kernel_templates(&template_state, &current->obs,
                                        &fft_coordinator))
                template_builds++;
            else
                template_reuses++;
        }

        /* The current correlation templates must be ready before the
         * next DAT can take the shared FFTW planning/execution lock. */
        if (ii + 1 < cmd->listnum)
            launch_prefetch_job(next, cmd, cmd->datalist[ii + 1], ii + 1,
                                &fft_coordinator);

        if (timing)
        {
            double stage_start_s = accel_wall_seconds_main();
            too_large = accelsearch_GPU(&current->obs, template_state.subharminfs, &cands, cmd);
            gpu_s += accel_wall_seconds_main() - stage_start_s;
        }
        else
        {
            too_large = accelsearch_GPU(&current->obs, template_state.subharminfs, &cands, cmd);
        }

        if (too_large)
        {
            fprintf(stderr, "GPU processing failed (search results too large), skipping candidate output\n");
            free_accelobs_gpu_cache(&current->obs);
            free_accelobs(&current->obs);
            current->loaded = 0;
            if (cands != NULL)
            {
                g_slist_foreach(cands, free_accelcand, NULL);
                g_slist_free(cands);
            }
            exit_code = 1;
            goto cleanup;
        }

        if (cmd->gpu_refine)
        {
            double refine_start_s = timing ? accel_wall_seconds_main() : 0.0;
            if (cmd->zmax)
                accelsearch_CPU2_trim_candidates(&cands, cmd, NULL);
            accel_gpu_refine_prepare(&current->obs, 1, &cands);
            /* CPU2 uses only the host FFT after the synchronized GPU fit. */
            free_accelobs_gpu_cache(&current->obs);
            if (timing)
            {
                double elapsed_s = accel_wall_seconds_main() - refine_start_s;
                gpu_refine_s += elapsed_s;
                gpu_s += elapsed_s;
            }
        }

        {
            Cpu2Job cpu2_job;
            memset(&cpu2_job, 0, sizeof(cpu2_job));
            cpu2_job.cands = cands;
            cpu2_job.obs = current->obs;
            cpu2_job.idata = current->idata;
            cpu2_job.cmd_snapshot = *cmd;
            cpu2_job.cmd_snapshot.ncpus = cpu2_worker.omp_threads;
            cpu2_job.rednoise_kind = current->rednoise_kind;
            cpu2_job.input_path = strdup(current->input_path);
            enqueue_cpu2_job(&cpu2_worker, &cpu2_job);
        }
        cands = NULL;
        current->loaded = 0;
        memset(&current->obs, 0, sizeof(current->obs));
        memset(&current->idata, 0, sizeof(current->idata));
        processed_files++;
        reset_prefetch_job(current);
        current_slot ^= 1;
    }

cleanup:
    destroy_cpu2_worker(&cpu2_worker);
    if (cmd->gpu_refine)
        accel_gpu_refine_finish();
    cpu2_s = cpu2_worker.total_s;
    drain_rednoise_writer(&writer);
    rednoise_write_s = writer.total_s;
    accelsearch_GPU_release_persistent();
    cleanup_prefetch_job(&jobs[0]);
    cleanup_prefetch_job(&jobs[1]);
    free_kernel_template_state(&template_state);
    free_input_paths(cmd);
    destroy_fft_work_coordinator(&fft_coordinator);

    if (timing)
    {
        double total_s = accel_wall_seconds_main() - total_start_s;
        fprintf(stderr,
                "[accel_timing] list total=%.3fs load=%.3fs cpu1=%.3fs prefetch_wait=%.3fs gpu=%.3fs gpu_refine=%.3fs cpu2=%.3fs cpu2_sort=%.3fs cpu2_harmonic=%.3fs cpu2_optimize=%.3fs cpu2_props=%.3fs cpu2_output=%.3fs rednoise_write=%.3fs files=%d template_builds=%d template_reuses=%d writer_tasks=%d requested_ncpus=%d reserve_ncpus=%d cpu2_budget=%d cpu2_workers=%d cpu2_omp_threads=%d candidate_workers=%d cpu2_queue=%d\n",
                total_s, load_s, cpu1_s, prefetch_wait_s, gpu_s, gpu_refine_s, cpu2_s,
                cpu2_worker.stages.sort_s,
                cpu2_worker.stages.harmonic_s,
                cpu2_worker.stages.optimize_s,
                cpu2_worker.stages.props_s,
                cpu2_worker.stages.output_s,
                rednoise_write_s, processed_files, template_builds,
                template_reuses, writer.tasks_completed,
                cpu2_worker.requested_ncpus, cpu2_worker.reserve_ncpus,
                cpu2_worker.cpu2_budget,
                cpu2_worker.worker_count, cpu2_worker.omp_threads,
                cpu2_worker.candidate_workers,
                cpu2_worker.queue_capacity);

    }

    const char *wisdom_out = getenv("PISCES_FFTW_WISDOM_OUT");
    if (exit_code == 0 && wisdom_out && wisdom_out[0])
        exit_code = save_fftw_wisdom(wisdom_out);
    return exit_code;
}
