/* PISCES native cuFFTDx launch interfaces.
 * Copyright (c) 2026 PISCES contributors. */
#pragma once
#include <cuda_runtime.h>
#include "fft_product_row.cuh"

/* Each translation unit is compiled only for its exact native SM. This keeps
 * MathDx headers and unsupported device instructions out of Pascal/cuFFT code. */
#define ACCEL_DX_DECLARE(SM) \
    bool accel_dx_group_sm##SM(int fftlen, int batch, int planes, int reuse, int fpb, \
                              const AccelFftSliceTable *table, cudaStream_t stream); \
    bool accel_dx_fundamental_sm##SM(int fftlen, int planes, AccelFundamentalRows row, cudaStream_t stream);
#ifdef ACCEL_DX_SM70
ACCEL_DX_DECLARE(70)
#endif
#ifdef ACCEL_DX_SM75
ACCEL_DX_DECLARE(75)
#endif
#ifdef ACCEL_DX_SM86
ACCEL_DX_DECLARE(86)
#endif
#ifdef ACCEL_DX_SM89
ACCEL_DX_DECLARE(89)
#endif
#undef ACCEL_DX_DECLARE
