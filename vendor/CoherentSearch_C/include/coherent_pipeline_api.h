#ifndef COHERENT_PIPELINE_API_H
#define COHERENT_PIPELINE_API_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int nharms;             /* default 120 */
    int maxdecim;           /* default 12 */
    double threshold;       /* default 5.0 */
    double lofreq;          /* default 0.05 */
    double hifreq;          /* default 0.0 (auto: nyquist/kmax) */
    int ncands;             /* default 200 */
    int blocksize;          /* default 65536 for GPU */
    int gpu_device;         /* default 0, -1 for CPU */
    int constamp;           /* 0 = PRESTO v6 synthesized noise (default), 1 = legacy constamp */
    const char *zaplist;    /* path to zaplist file, or NULL */
    double baryv;           /* v/c for zaplist, default 0.0 */
    int skip_profiles;      /* reserved for ABI compatibility; pipeline never exports profiles */
} CoherentPipelineConfig;

void coherent_pipeline_default_config(CoherentPipelineConfig *cfg);

/* Run coherent search on a single .dat file over an array of acceleration trials.
 * Output candidate files are written to outdir named <stem>_acc<tag>_red.cohout */
int coherent_pipeline_search_dat(
    const char *dat_path,
    const char *inf_path,
    const double *accels,
    int n_accels,
    const CoherentPipelineConfig *cfg,
    const char *outdir
);

/* Shared-GPU entry: caller retains borrowed N/2 complex64 spectra until return.
 * host_spectrum may be NULL when device_spectrum is provided for GPU search.
 * Spectra are already PRESTO-whitened/zapped; DC bin is (1,0), Nyquist omitted.
 * One context fixes search config and reuses interpolation/CUDA plans across DMs. */
void *coherent_spectrum_context_create(const CoherentPipelineConfig *cfg);
void coherent_spectrum_context_free(void *context);
int coherent_pipeline_search_spectrum(
    void *context, const float *host_spectrum, const void *device_spectrum,
    const char *inf_path, double accel, const char *outdir);

/* Device-only pipeline entry; no host spectrum, duty-cycle reconstruction or profiles. */
int coherent_pipeline_search_device_spectrum(
    void *context, const void *device_spectrum, const char *inf_path,
    double accel, const char *outdir);

/* Run coherent search on a manifest file (format: dat_path \t accels_csv \t [hifreq]).
 * Outputs <stem>_acc<tag>_red.cohout files directly into outdir */
int coherent_pipeline_search_manifest(
    const char *manifest_path,
    const CoherentPipelineConfig *cfg,
    const char *outdir
);

/* As above, with an inclusive limit on candidate spin frequency in Hz.
 * A limit of zero preserves the original unbounded output. */
int coherent_pipeline_search_manifest_bounded(
    const char *manifest_path,
    const CoherentPipelineConfig *cfg,
    const char *outdir,
    double output_fmax
);

/* As above, with an explicit duplicate tolerance in Fourier bins. */
int coherent_pipeline_search_manifest_with_tolerance(
    const char *manifest_path,
    const CoherentPipelineConfig *cfg,
    const char *outdir,
    double output_fmax,
    double drtol
);

/* GPU proposal floors for spin periods <10 ms, <100 ms, <1 s and >=1 s.
 * The scalar threshold still applies to all four bands. */
int coherent_pipeline_search_manifest_with_period_thresholds(
    const char *manifest_path, const CoherentPipelineConfig *cfg,
    const char *outdir, double output_fmax, double drtol,
    const double period_thresholds[4]);

#ifdef __cplusplus
}
#endif

#endif /* COHERENT_PIPELINE_API_H */
