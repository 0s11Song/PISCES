#include "coherent_search.h"
#include "coherent_pipeline_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <pthread.h>

#ifdef CS_HAVE_CUDA
#include <cuda_runtime.h>
#endif

static void pipeline_error(const char *format, ...)
{
    char message[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    cs_search_set_error(message);
    fprintf(stderr, "[pipeline] Error: %s\n", message);
}

void coherent_pipeline_default_config(CoherentPipelineConfig *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->nharms = 120;
    cfg->maxdecim = 12;
    cfg->threshold = 5.0;
    cfg->lofreq = 0.05;
    cfg->hifreq = 0.0; /* 0 means automatic */
    cfg->ncands = 200;
    cfg->blocksize = 65536;
    cfg->gpu_device = 0;
    cfg->constamp = 0; /* 0 = PRESTO v6 synthesized noise */
    cfg->zaplist = NULL;
    cfg->baryv = 0.0;
    cfg->skip_profiles = 1;
}

static void format_accel_tag(double a, char *buf, size_t buflen)
{
    const char *sign = (a >= 0.0) ? "+" : "-";
    double val = fabs(a);
    snprintf(buf, buflen, "%s%.3f", sign, val);
}

static void get_stem(const char *path, char *stem, size_t stemlen)
{
    const char *p = strrchr(path, '/');
    const char *base = p ? p + 1 : path;
    snprintf(stem, stemlen, "%s", base);
    size_t len = strlen(stem);
    if (len >= 4 && strcmp(stem + len - 4, ".dat") == 0) {
        stem[len - 4] = '\0';
    } else if (len >= 4 && strcmp(stem + len - 4, ".fft") == 0) {
        stem[len - 4] = '\0';
    }
}

static void mkdir_p(const char *dir)
{
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    size_t len = strlen(tmp);
    if (len > 0 && tmp[len - 1] == '/') tmp[len - 1] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

static int search_and_export_spectrum(const FFTFile *ft, const SearchParams *params,
    const CoherentPipelineConfig *cfg, SearchCache *cache, double hifreq,
    double accel, const char *stem, const char *outdir, double output_fmax,
    double drtol, const double *period_thresholds)
{
    CandidateList cands = search_file_period_thresholds(
        ft, params, cfg->lofreq, hifreq, 100, cfg->blocksize,
        cfg->threshold, 1, drtol, 1, 16,
        NULL, 0, 0, 1, "", cache, 0.5,
        cfg->gpu_device, output_fmax, period_thresholds
    );

    if (*cs_search_last_error()) {
        pipeline_error("search failed for '%s' trial %d (acc=%.3f): %s",
               ft->path, 0, accel, cs_search_last_error());
        candlist_free(&cands);
        return -1;
    }

    /* Format candidate file path: <stem>_acc<tag>_red.cohout */
    char tag[32];
    format_accel_tag(accel, tag, sizeof(tag));
    char outpath[1024];
    snprintf(outpath, sizeof(outpath), "%s/%s_acc%s_red.cohout", outdir, stem, tag);

    /* Sort by metric descending and limit candidates */
    candlist_sort_metric_desc(&cands);
    if (cfg->ncands > 0 && (int)cands.n > cfg->ncands) {
        cands.n = (size_t)cfg->ncands;
    }

    /* GPU records include the width from the boxcar that set the score. */
    if (write_candidates(&cands, outpath, cfg->threshold) != 0) {
        pipeline_error("cannot write candidates '%s'", outpath);
        remove(outpath);
        candlist_free(&cands);
        return -1;
    }
    candlist_free(&cands);
    return 0;
}

static void cpu_quadratic_warp(const float *in, float *out, long long nsamples, double accel, double dt)
{
    if (fabs(accel) < 1e-12) {
        if (in != out) memcpy(out, in, (size_t)nsamples * sizeof(float));
        return;
    }
    const double accel_fact = (accel * dt) / (2.0 * 299792458.0);
    long long idx;
    #pragma omp parallel for private(idx) schedule(static)
    for (idx = 0; idx < nsamples; idx++) {
        double x = (double)idx;
        long long src = llround(x + accel_fact * x * (x - (double)nsamples));
        out[idx] = (src >= 0 && src < nsamples) ? in[src] : 0.0f;
    }
}

typedef struct {
    const char *path;
    const char *inf_path;
    SimpleInf inf;
    float *raw;
    DatPipe **pipe;
    int prefetch_spectrum;
    FFTFile spectrum;
    char error[1024];
} DatInput;

typedef struct {
    SearchParams params;
    SearchCache cache;
    DatPipe *pipes[2];
    double output_fmax;
    double drtol;
    const double *period_thresholds;
} DatSession;

static void dat_session_init(DatSession *session, const CoherentPipelineConfig *cfg)
{
    memset(session, 0, sizeof(*session));
    session->drtol = 1.0;
    params_defaults(&session->params);
    session->params.nharms = cfg->nharms;
    session->params.threshold = cfg->threshold;
    session->params.ndecim = decimation_set(cfg->nharms, cfg->maxdecim,
                                            session->params.decimations, 64);
    session->params.precision = CS_PREC_F32;
    session->params.sigma = CS_SIGMA_ANALYTIC;
}

static void dat_session_free(DatSession *session)
{
    search_cache_free(&session->cache);
    datpipe_free(session->pipes[0]);
    datpipe_free(session->pipes[1]);
}

static void dat_input_free(DatInput *input)
{
    free(input->raw);
    fftfile_close(&input->spectrum);
    inf_free(&input->inf);
}

/* This worker touches only its own CPU input. Transfer errors at join, never
 * through the search thread's error state. One pending row bounds read-ahead. */
static void *dat_input_load(void *arg)
{
    DatInput *input = arg;
    /* 1. Determine .inf file path */
    char inf_path[1024];
    if (input->inf_path && input->inf_path[0]) {
        snprintf(inf_path, sizeof(inf_path), "%s", input->inf_path);
    } else {
        snprintf(inf_path, sizeof(inf_path), "%s", input->path);
        size_t len = strlen(inf_path);
        if (len >= 4 && strcmp(inf_path + len - 4, ".dat") == 0) {
            strcpy(inf_path + len - 4, ".inf");
        } else {
            strncat(inf_path, ".inf", sizeof(inf_path) - len - 1);
        }
    }

    SimpleInf *inf = &input->inf;
    if (inf_read(inf_path, inf) != 0) {
        snprintf(input->error, sizeof(input->error), "cannot read inf file '%s'", inf_path);
        return NULL;
    }
    if (!inf->has_N || !inf->has_dt || inf->N <= 0 || !isfinite(inf->dt) || inf->dt <= 0.0 || (uint64_t)inf->N > SIZE_MAX / sizeof(float)) {
        snprintf(input->error, sizeof(input->error), "invalid N or dt in '%s'", inf_path);
        return NULL;
    }
    long long N = inf->N;

    /* 2. Read raw samples from .dat file */
    FILE *f = fopen(input->path, "rb");
    if (!f) {
        snprintf(input->error, sizeof(input->error), "cannot open dat file '%s': %s", input->path, strerror(errno));
        return NULL;
    }
    float *h_raw = (float *)malloc((size_t)N * sizeof(float));
    input->raw = h_raw;
    if (!h_raw) {
        snprintf(input->error, sizeof(input->error), "cannot allocate raw samples for '%s'", input->path);
        fclose(f);
        return NULL;
    }
    size_t got = fread(h_raw, sizeof(float), (size_t)N, f);
    fclose(f);
    if (got != (size_t)N) {
        snprintf(input->error, sizeof(input->error), "read %zu floats, expected %lld from '%s'", got, N, input->path);
        return NULL;
    }

    if (input->prefetch_spectrum) {
        if (!*input->pipe) *input->pipe = datpipe_create(6, 100, 6.0);
        if (!*input->pipe ||
            datpipe_redfft_inf(*input->pipe, h_raw, inf, input->path, &input->spectrum) != 0)
            snprintf(input->error, sizeof(input->error), "realfft/rednoise failed for '%s'", input->path);
        free(input->raw);
        input->raw = NULL;
    }

    return NULL;
}

static int search_dat_input(DatInput *input, const double *accels, int n_accels,
    const CoherentPipelineConfig *cfg, const char *outdir, DatSession *session)
{
    cs_search_set_error(NULL);
    if (input->error[0]) {
        pipeline_error("%s", input->error);
        return -1;
    }
    const char *dat_path = input->path;
    SimpleInf inf = input->inf;
    float *h_raw = input->raw;
    long long N = inf.N;
    double dt = inf.dt;
    double T = (double)N * dt;
    mkdir_p(outdir);
    /* 3. GPU or CPU memory setup */
#ifdef CS_HAVE_CUDA
    float *d_raw = NULL, *d_warped = NULL;
#endif
    int needs_warp = 0;
    for (int i = 0; i < n_accels; i++) {
        if (accels[i] != 0.0) needs_warp = 1;
    }
    float *h_warped = needs_warp ? (float *)malloc((size_t)N * sizeof(float)) : NULL;
    int use_gpu = (cfg->gpu_device >= 0);
    ZapList zaplist;
    int have_zap = 0;
    DatPipe *pipe = *input->pipe;
    int n_success = 0;
    if (needs_warp && !h_warped) {
        pipeline_error("cannot allocate CPU warp buffer for '%s'", dat_path);
        goto cleanup;
    }
#ifdef CS_HAVE_CUDA
    if (use_gpu) {
        cudaError_t err = cudaSetDevice(cfg->gpu_device);
        if (err == cudaSuccess && needs_warp)
            err = cudaMalloc((void **)&d_raw, (size_t)N * sizeof(float));
        if (err == cudaSuccess && needs_warp)
            err = cudaMalloc((void **)&d_warped, (size_t)N * sizeof(float));
        if (err == cudaSuccess && needs_warp)
            err = cudaMemcpy(d_raw, h_raw, (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            pipeline_error("GPU setup/upload failed for '%s' on device %d: %s (code %d)",
                           dat_path, cfg->gpu_device, cudaGetErrorString(err), (int)err);
            goto cleanup;
        }
    }
#else
    if (use_gpu) {
        pipeline_error("GPU requested for '%s' but this build has no CUDA support", dat_path);
        goto cleanup;
    }
#endif

    /* 4. Prepare ZapList */
    if (cfg->zaplist && cfg->zaplist[0] && strcmp(cfg->zaplist, "none") != 0) {
        if (zaplist_read(cfg->zaplist, &zaplist) != 0) {
            pipeline_error("cannot read zaplist '%s'", cfg->zaplist);
            goto cleanup;
        }
        have_zap = 1;
        fprintf(stderr, "[pipeline] Loaded %d birdies from '%s'\n", zaplist.n, cfg->zaplist);
    }

    /* Parameters have stable identity for cross-DAT SearchCache hits. */
    SearchParams *params = &session->params;

    /* Compute frequency bounds */
    int kmax = 1;
    for (int i = 0; i < params->ndecim; i++) {
        if (params->decimations[i] > kmax) kmax = params->decimations[i];
    }
    double nyquist = 0.5 / dt;
    double hifreq = (cfg->hifreq > 0.0) ? cfg->hifreq : (nyquist / (double)kmax);
    if (hifreq > nyquist / (double)kmax) hifreq = nyquist / (double)kmax;

    if (!pipe) *input->pipe = pipe = datpipe_create(6, 100, 6.0);
    if (!pipe) {
        pipeline_error("cannot create realfft/rednoise pipeline for '%s'", dat_path);
        goto cleanup;
    }

    char stem[512];
    get_stem(dat_path, stem, sizeof(stem));

    fprintf(stderr, "[pipeline] Processing %s (N=%lld, T=%.2fs, DM=%.2f, %d accels)\n",
            dat_path, N, T, inf.DM, n_accels);

    /* 6. Acceleration search loop */
    for (int a_idx = 0; a_idx < n_accels; a_idx++) {
        double accel = accels[a_idx];
        const float *cur_samples;

        /* Zero acceleration uses the original samples directly; the FFT is on CPU. */
        if (accel == 0.0) {
            cur_samples = h_raw;
        } else
#ifdef CS_HAVE_CUDA
        if (use_gpu && d_raw && d_warped) {
            if (cs_cuda_warp(d_raw, d_warped, N, accel, dt, NULL) != 0) {
                pipeline_error("GPU warp failed for '%s' trial %d (acc=%.3f): %s",
                               dat_path, a_idx, accel, cs_search_last_error());
                break;
            }
            cudaError_t err = cudaMemcpy(h_warped, d_warped, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
                pipeline_error("GPU warp download failed for '%s' trial %d: %s (code %d)",
                               dat_path, a_idx, cudaGetErrorString(err), (int)err);
                break;
            }
            cur_samples = h_warped;
        } else
#endif
        {
            cpu_quadratic_warp(h_raw, h_warped, N, accel, dt);
            cur_samples = h_warped;
        }

        /* In-memory PRESTO v6 realfft + rednoise */
        FFTFile ft = input->spectrum;
        memset(&input->spectrum, 0, sizeof(input->spectrum));
        if (!ft.amps && datpipe_redfft_inf(pipe, cur_samples, &inf, dat_path, &ft) != 0) {
            fprintf(stderr, "[pipeline] Error: realfft/rednoise failed on trial %d (acc=%.3f)\n",
                    a_idx, accel);
            cs_search_set_error("realfft/rednoise failed");
            fftfile_close(&ft);
            break;
        }

        /* In-memory PRESTO v6 birdie zapping with bit-exact MT19937 synthesized noise */
        if (have_zap) {
            zap_reset_rng(ZAPSEED);
            if (zaplist_apply_mode(&zaplist, &ft, cfg->baryv, cfg->constamp) < 0) {
                pipeline_error("zapping failed for '%s' trial %d (acc=%.3f)", dat_path, a_idx, accel);
                fftfile_close(&ft);
                break;
            }
        }

        int result = search_and_export_spectrum(&ft, params, cfg, &session->cache,
            hifreq, accel, stem, outdir, session->output_fmax, session->drtol,
            session->period_thresholds);
        fftfile_close(&ft);
        if (result != 0) break;
        n_success++;
    }

cleanup:
    /* 7. Cleanup */
    if (have_zap) zaplist_free(&zaplist);
#ifdef CS_HAVE_CUDA
    if (d_raw) cudaFree(d_raw);
    if (d_warped) cudaFree(d_warped);
#endif
    free(h_warped);

    return (n_success == n_accels) ? 0 : 1;
}

int coherent_pipeline_search_dat(
    const char *dat_path, const char *inf_path, const double *accels, int n_accels,
    const CoherentPipelineConfig *cfg, const char *outdir)
{
    cs_search_set_error(NULL);
    if (!dat_path || !accels || n_accels <= 0 || !cfg || !outdir) {
        pipeline_error("invalid search_dat arguments");
        return -1;
    }
    DatSession session;
    dat_session_init(&session, cfg);
    DatInput input = {.path = dat_path, .inf_path = inf_path, .pipe = &session.pipes[0]};
    dat_input_load(&input);
    int result = search_dat_input(&input, accels, n_accels, cfg, outdir, &session);
    dat_input_free(&input);
    dat_session_free(&session);
    return result;
}

/* Read ahead one row. For a single zero-acceleration GPU search also prepare
 * its spectrum in a separate DatPipe; the consumer owns the other slot. */
typedef struct {
    DatInput input;
    CoherentPipelineConfig cfg;
    double *accels;
    int n_accels;
    size_t line;
    pthread_t thread;
    int started;
} ManifestRow;

typedef struct {
    DatSession search;
    ManifestRow *pending;
    const char *outdir;
} ManifestSession;

static void manifest_row_free(ManifestRow *row)
{
    if (!row) return;
    if (row->started) pthread_join(row->thread, NULL);
    dat_input_free(&row->input);
    free((void *)row->input.path);
    free(row->accels);
    free(row);
}

static int manifest_finish_pending(ManifestSession *session)
{
    ManifestRow *row = session->pending;
    if (!row) return 0;
    if (row->started) {
        pthread_join(row->thread, NULL);
        row->started = 0;
    }
    int rc = search_dat_input(&row->input, row->accels, row->n_accels,
                              &row->cfg, session->outdir, &session->search);
    if (rc != 0)
        fprintf(stderr, "[pipeline] Error: search failed at manifest line %zu; stopping\n", row->line);
    manifest_row_free(row);
    session->pending = NULL;
    return rc;
}

static int manifest_submit(ManifestSession *session, const char *path,
    const double *accels, int count, const CoherentPipelineConfig *cfg, size_t line)
{
    ManifestRow *next = calloc(1, sizeof(*next));
    if (!next) { pipeline_error("cannot allocate manifest row"); return -1; }
    next->input.path = strdup(path);
    next->accels = malloc((size_t)count * sizeof(double));
    if (!next->input.path || !next->accels) {
        pipeline_error("cannot allocate manifest row input");
        manifest_row_free(next);
        return -1;
    }
    memcpy(next->accels, accels, (size_t)count * sizeof(double));
    next->n_accels = count;
    next->cfg = *cfg;
    next->line = line;
    next->input.prefetch_spectrum = cfg->gpu_device >= 0 && count == 1 && accels[0] == 0.0;
    int slot = next->input.prefetch_spectrum && session->pending &&
        session->pending->input.pipe == &session->search.pipes[0];
    next->input.pipe = &session->search.pipes[slot];
    if (pthread_create(&next->thread, NULL, dat_input_load, &next->input) == 0)
        next->started = 1;
    else
        dat_input_load(&next->input); /* Preserve search if a worker cannot start. */
    if (manifest_finish_pending(session) != 0) {
        manifest_row_free(next);
        return -1;
    }
    session->pending = next;
    return 0;
}

typedef struct {
    CoherentPipelineConfig cfg;
    SearchParams params;
    SearchCache cache;
} SpectrumContext;

void *coherent_spectrum_context_create(const CoherentPipelineConfig *cfg)
{
    cs_search_set_error(NULL);
    SpectrumContext *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        pipeline_error("cannot allocate spectrum search context");
        return NULL;
    }
    ctx->cfg = *cfg;
    params_defaults(&ctx->params);
    ctx->params.nharms = cfg->nharms;
    ctx->params.threshold = cfg->threshold;
    ctx->params.ndecim = decimation_set(cfg->nharms, cfg->maxdecim,
                                       ctx->params.decimations, 64);
    ctx->params.precision = CS_PREC_F32;
    ctx->params.sigma = CS_SIGMA_ANALYTIC;
    return ctx;
}

void coherent_spectrum_context_free(void *context)
{
    SpectrumContext *ctx = context;
    if (!ctx) return;
    search_cache_free(&ctx->cache);
    free(ctx);
}

int coherent_pipeline_search_spectrum(void *context, const float *host_spectrum,
    const void *device_spectrum, const char *inf_path, double accel, const char *outdir)
{
    cs_search_set_error(NULL);
    SpectrumContext *ctx = context;
    FFTFile ft = {0};
    if (inf_read(inf_path, &ft.inf) != 0) {
        pipeline_error("cannot read inf file '%s'", inf_path);
        return -1;
    }
    if (!ft.inf.has_N || !ft.inf.has_dt || ft.inf.N <= 0 ||
        ft.inf.N % 2 || ft.inf.dt <= 0.0) {
        pipeline_error("spectrum requires positive even N and positive dt in '%s'", inf_path);
        inf_free(&ft.inf);
        return -1;
    }
    ft.path = strdup(inf_path);
    ft.N = ft.inf.N;
    ft.T = (double)ft.N * ft.inf.dt;
    ft.df = 1.0 / ft.T;
    ft.dereddened = ft.detrended = 1;
    ft.amps = (float *)host_spectrum;
    ft.device_amps = device_spectrum;
    ft.namps = ft.N / 2;
    /* The device-only path never reads host amplitudes. */
    ft.DC = host_spectrum ? host_spectrum[0] : 1.0f;
    ft.Nyquist = host_spectrum ? host_spectrum[1] : 0.0f;
    int kmax = 1;
    for (int i = 0; i < ctx->params.ndecim; i++) {
        if (ctx->params.decimations[i] > kmax) kmax = ctx->params.decimations[i];
    }
    double maxfreq = 0.5 / ft.inf.dt / kmax;
    double hifreq = ctx->cfg.hifreq > 0.0 ? fmin(ctx->cfg.hifreq, maxfreq) : maxfreq;
    char stem[512];
    get_stem(inf_path, stem, sizeof(stem));
    size_t len = strlen(stem);
    if (len >= 4 && strcmp(stem + len - 4, ".inf") == 0) stem[len - 4] = '\0';
    mkdir_p(outdir);
    int result = search_and_export_spectrum(&ft, &ctx->params, &ctx->cfg,
                                            &ctx->cache, hifreq, accel, stem, outdir, 0.0, 1.0, NULL);
    fftfile_close(&ft);
    return result;
}

int coherent_pipeline_search_device_spectrum(void *context,
    const void *device_spectrum, const char *inf_path, double accel, const char *outdir)
{
    return coherent_pipeline_search_spectrum(context, NULL, device_spectrum,
                                             inf_path, accel, outdir);
}

static int manifest_number(const char *text, double *value)
{
    char *end;
    errno = 0;
    double parsed = strtod(text, &end);
    if (end == text || errno == ERANGE || !isfinite(parsed)) return -1;
    while (isspace((unsigned char)*end)) end++;
    if (*end) return -1;
    *value = parsed;
    return 0;
}

static int manifest_accels(char *text, double **values, int *count)
{
    size_t capacity = 1;
    for (const char *p = text; *p; p++) {
        if (*p == ',') capacity++;
    }
    if (capacity > INT_MAX || capacity > SIZE_MAX / sizeof(double)) return -2;
    double *accels = malloc(capacity * sizeof(*accels));
    if (!accels) return -3;
    char *token = text;
    int n = 0;
    while (token) {
        char *comma = strchr(token, ',');
        if (comma) *comma = '\0';
        if (manifest_number(token, &accels[n]) != 0) {
            free(accels);
            return -1;
        }
        n++;
        token = comma ? comma + 1 : NULL;
    }
    *values = accels;
    *count = n;
    return 0;
}

int coherent_pipeline_search_manifest_with_tolerance(
    const char *manifest_path,
    const CoherentPipelineConfig *cfg,
    const char *outdir,
    double output_fmax, double drtol)
{
    return coherent_pipeline_search_manifest_with_period_thresholds(
        manifest_path, cfg, outdir, output_fmax, drtol, NULL);
}

int coherent_pipeline_search_manifest_with_period_thresholds(
    const char *manifest_path, const CoherentPipelineConfig *cfg,
    const char *outdir, double output_fmax, double drtol,
    const double period_thresholds[4])
{
    cs_search_set_error(NULL);
    if (!manifest_path || !cfg || !outdir) return -1;
    if (period_thresholds) {
        if (cfg->gpu_device < 0) {
            pipeline_error("period thresholds require GPU search");
            return -1;
        }
        for (int i = 0; i < 4; i++) {
            if (!isfinite(period_thresholds[i]) || period_thresholds[i] <= 0.0) {
                pipeline_error("period thresholds must be finite and positive");
                return -1;
            }
        }
    }
    if (!isfinite(output_fmax) || output_fmax < 0.0) {
        pipeline_error("candidate spin-frequency limit must be finite and non-negative");
        return -1;
    }
    FILE *f = fopen(manifest_path, "r");
    if (!f) {
        fprintf(stderr, "[pipeline] Error: cannot open manifest '%s'\n", manifest_path);
        return -1;
    }

    ManifestSession session = {.outdir = outdir};
    dat_session_init(&session.search, cfg);
    session.search.output_fmax = output_fmax;
    session.search.drtol = drtol;
    session.search.period_thresholds = period_thresholds;
    char *line = NULL;
    size_t line_capacity = 0;
    ssize_t line_length;
    size_t line_num = 0;
    int errors = 0;
    size_t rows = 0;

    while ((line_length = getline(&line, &line_capacity, f)) >= 0) {
        line_num++;
        if (memchr(line, '\0', (size_t)line_length)) {
            fprintf(stderr, "[pipeline] Error: NUL byte in manifest line %zu\n", line_num);
            errors++;
            continue;
        }
        while (line_length > 0 && (line[line_length - 1] == '\n' || line[line_length - 1] == '\r'))
            line[--line_length] = '\0';
        char *content = line;
        while (isspace((unsigned char)*content)) content++;
        if (!*content || *content == '#') continue;

        char *dat_path = line;
        char *tab1 = strchr(dat_path, '\t');
        if (!tab1 || tab1 == dat_path) {
            fprintf(stderr, "[pipeline] Error: missing path or acceleration column in manifest line %zu\n", line_num);
            errors++;
            continue;
        }
        *tab1 = '\0';
        char *accels_str = tab1 + 1;
        char *tab2 = strchr(accels_str, '\t');
        double row_hifreq = cfg->hifreq;
        if (tab2) {
            *tab2 = '\0';
            if (manifest_number(tab2 + 1, &row_hifreq) != 0 || row_hifreq < 0.0) {
                fprintf(stderr, "[pipeline] Error: invalid hifreq in manifest line %zu\n", line_num);
                errors++;
                continue;
            }
        }

        double *accels = NULL;
        int n_accels = 0;
        int accel_status = manifest_accels(accels_str, &accels, &n_accels);
        if (accel_status != 0) {
            const char *reason = "invalid acceleration list";
            if (accel_status == -2) reason = "acceleration count exceeds API or addressable allocation range";
            if (accel_status == -3) reason = "cannot allocate acceleration list";
            fprintf(stderr, "[pipeline] Error: %s in manifest line %zu\n", reason, line_num);
            errors++;
            continue;
        }

        CoherentPipelineConfig row_cfg = *cfg;
        if (row_hifreq > 0.0) row_cfg.hifreq = row_hifreq;

        int rc = manifest_submit(&session, dat_path, accels, n_accels, &row_cfg, line_num);
        free(accels);
        rows++;
        if (rc != 0) {
            errors++;
            break;
        }
    }

    if (ferror(f) || (!feof(f) && errors == 0)) {
        fprintf(stderr, "[pipeline] Error: cannot read manifest '%s'\n", manifest_path);
        errors++;
    }
    if (rows == 0 && errors == 0) {
        fprintf(stderr, "[pipeline] Error: manifest '%s' contains no search trials\n", manifest_path);
        errors++;
    }
    if (manifest_finish_pending(&session) != 0) errors++;
    dat_session_free(&session.search);
    free(line);
    fclose(f);
    return errors ? 1 : 0;
}

int coherent_pipeline_search_manifest_bounded(
    const char *manifest_path,
    const CoherentPipelineConfig *cfg,
    const char *outdir,
    double output_fmax)
{
    return coherent_pipeline_search_manifest_with_tolerance(manifest_path, cfg, outdir,
                                                           output_fmax, 1.0);
}

int coherent_pipeline_search_manifest(
    const char *manifest_path,
    const CoherentPipelineConfig *cfg,
    const char *outdir)
{
    return coherent_pipeline_search_manifest_bounded(manifest_path, cfg, outdir, 0.0);
}
