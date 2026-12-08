#ifndef ACCEL_FFT_BOUNDS_H
#define ACCEL_FFT_BOUNDS_H

static inline int accel_fft_output_window_valid(int fftlen, int offset,
                                                int max_rs_len)
{
    if (fftlen <= 0 || offset < 0 || max_rs_len <= 0)
        return 0;
    if (offset > fftlen)
        return 0;
    return max_rs_len <= (fftlen - offset);
}

static inline int accel_fft_pair_count(int complex_count)
{
    if (complex_count <= 0)
        return 0;
    return (complex_count + 1) / 2;
}

#endif
