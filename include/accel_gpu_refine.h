#ifndef PISCES_ACCEL_GPU_REFINE_H
#define PISCES_ACCEL_GPU_REFINE_H

#ifdef __cplusplus
extern "C" {
#endif

#include "accelsearch_cmd.h"
#include "accel.h"

int accel_gpu_refine_dm_batch(unsigned long long fft_bytes);
void accel_gpu_refine_prepare(const accelobs *series, int nfiles, GSList *const *candidates);
void accel_gpu_refine_release_fft(const fcomplex *fft);
void accel_gpu_refine_finish(void);
int accelsearch_CPU2_trim_candidates(GSList **cands, const Cmdline *cmd,
                                    AccelCpu2Timing *timing);
void accelsearch_CPU2_trimmed_nocleanup_timed(GSList **cands, accelobs *obs,
                                             infodata *idata, Cmdline *cmd,
                                             AccelCandExecutor *executor,
                                             AccelCpu2Timing *timing);

#ifdef __cplusplus
}
#endif

#endif
