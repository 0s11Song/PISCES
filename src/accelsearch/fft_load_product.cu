#include "fft_product_row.cuh"

// Source spectra are separate from the in-place buffer supplied to cuFFT.
__device__ cufftComplex accel_load_product_4096(void *, unsigned long long offset,
                                                void *info, void *)
{
    return load_product_row(offset, info);
}

__device__ cufftComplex accel_load_slices_4096(void *, unsigned long long offset,
                                               void *info, void *)
{
    return load_product_slice(offset, info);
}
