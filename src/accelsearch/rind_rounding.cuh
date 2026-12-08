/*
 * PISCES acceleration search: exact dyadic subharmonic frequency indices.
 * Copyright (c) 2026 PISCES contributors.
 */
#pragma once
#ifdef __CUDACC__
#define ACCEL_RIND_INLINE __host__ __device__ __forceinline__
#else
#define ACCEL_RIND_INLINE inline
#endif

/* Round val / 2^shift to nearest even. The arithmetic right shift and
 * masked remainder implement floor division, including negative bias. */
ACCEL_RIND_INLINE int round_dyadic_even(int val, int shift)
{
    const int q = val >> shift;
    const int rem = val & ((1 << shift) - 1);
    const int half = 1 << (shift - 1);
    return q + ((rem > half) || (rem == half && (q & 1)));
}

/* phase is 4*fullrlo modulo 256. Dropping multiples of 256 changes
 * round(4*fullrlo*num/2^shift) by a multiple of eight, preserving
 * both parity and the floor-to-integer Fourier-bin origin. The bias
 * subtracts that origin in numerator units before the per-bin lookup. */
ACCEL_RIND_INLINE int dyadic_rind_bias(int phase, int num, int shift)
{
    const int raw = phase * num;
    const int origin = round_dyadic_even(raw, shift) & ~3;
    return raw - (origin << shift);
}
#undef ACCEL_RIND_INLINE
