/* PISCES fused IFFT shape checks. Copyright (c) 2026 PISCES contributors. */
#ifndef PISCES_ACCEL_DX_BOUNDS_H
#define PISCES_ACCEL_DX_BOUNDS_H

/* One template per grid y coordinate. Return zero for cuFFT fallback. */
static inline int accel_dx_plane_count(long long total_ffts, int batch)
{
    if (batch <= 0 || total_ffts <= 0 || total_ffts % batch)
        return 0;
    const long long planes = total_ffts / batch;
    return planes <= 65535 ? (int)planes : 0;
}

#endif
