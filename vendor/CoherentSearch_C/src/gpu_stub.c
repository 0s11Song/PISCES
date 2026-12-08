/* Stubs used when the binary is built without CUDA (make GPU=0). */
#include "coherent_search.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

int cs_gpu_available(int device, char *errbuf, size_t errlen)
{
    (void)device;
    if (errbuf && errlen)
        snprintf(errbuf, errlen,
                 "this build has no CUDA support (rebuild with GPU=1)");
    return 0;
}

GpuSession *cs_gpu_session_create(const FFTFile *ft, const SearchParams *p,
                                  const DirectPlanSet *dplans,
                                  const long long *cstarts, long long total,
                                  int Nprof, long long nchunks,
                                  double r_lo, double lodr, int device)
{
    (void)ft; (void)p; (void)dplans; (void)cstarts; (void)total;
    (void)Nprof; (void)nchunks; (void)r_lo; (void)lodr; (void)device;
    cs_search_set_error("this build has no CUDA support (rebuild with GPU=1)");
    return NULL;
}
int cs_gpu_session_matches(const GpuSession *s, const FFTFile *ft,
                           const SearchParams *p, int Nprof, long long total,
                           double r_lo, double lodr, int device)
{
    (void)s; (void)ft; (void)p; (void)Nprof; (void)total;
    (void)r_lo; (void)lodr; (void)device;
    return 0;
}
CandidateList cs_gpu_session_run(GpuSession *s, const FFTFile *ft,
                                 double threshold)
{
    return cs_gpu_session_run_bounded(s, ft, threshold, INFINITY);
}
CandidateList cs_gpu_session_run_bounded(GpuSession *s, const FFTFile *ft,
                                        double threshold, double output_r)
{
    return cs_gpu_session_run_thresholds(s, ft, threshold, output_r, NULL);
}
CandidateList cs_gpu_session_run_thresholds(GpuSession *s, const FFTFile *ft,
                                          double threshold, double output_r,
                                          const double *period_thresholds)
{
    (void)s; (void)ft; (void)threshold; (void)output_r;
    (void)period_thresholds;
    CandidateList empty;
    candlist_init(&empty);
    cs_search_set_error("this build has no CUDA support (rebuild with GPU=1)");
    return empty;
}
void cs_gpu_session_free(GpuSession *s) { (void)s; }

CandidateList cs_gpu_search_region(const FFTFile *ft, const SearchParams *p,
                                   const DirectPlanSet *dplans,
                                   const long long *cstarts, long long total,
                                   int Nprof, long long nchunks,
                                   double r_lo, double r_hi, double lodr,
                                   double threshold,
                                   int device)
{
    (void)ft; (void)p; (void)dplans; (void)cstarts; (void)total;
    (void)Nprof; (void)nchunks; (void)r_lo; (void)r_hi; (void)lodr;
    (void)threshold; (void)device;
    CandidateList empty;
    candlist_init(&empty);
    cs_search_set_error("this build has no CUDA support (rebuild with GPU=1)");
    return empty;
}

int cs_cuda_warp(const float *d_in, float *d_out, long long nsamples,
                 double accel, double dt, void *stream)
{
    (void)d_in; (void)d_out; (void)nsamples; (void)accel; (void)dt; (void)stream;
    return -1;
}
