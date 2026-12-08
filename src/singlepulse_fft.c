/* SPDX-License-Identifier: GPL-2.0-or-later
 * Derived from PRESTO src/fastffts.c, realfft().
 * Cache the original trig recurrence; retain PRESTO's packed FFT layout,
 * complex FFT calls, floating-point expressions and inverse normalization.
 */
#include "ransomfft.h"
static __thread long cached_n[2];
static __thread double *cached_wr[2], *cached_wi[2];
void singlepulse_realfft(float idata[], long n, int isign)
/*  This is a modified version of the NR routine with correct (-)  */
/*  exponent.  It uses the above tablesixstepfft making it very    */
/*  fast.  The forward transform (i.e. normal FFT) is isign=-1     */
{
    long nby2, il, ih;
    double cc, h1r, h1i, h2r, h2i, h2rwr, h2iwr, h2rwi, h2iwi;
    double wr, wi, wpr, wpi, tmp1, theta;
    fcomplex *data;

    if (n % 2) {
        printf("\nrealfft() arrays lengths must be evenly divisible by 2.\n\n");
        exit(-1);
    }
    nby2 = n >> 1;
    data = (fcomplex *) idata;
    if (isign == -1) {
        cc = -0.5;
        theta = -TWOPI / (double) n;
        COMPLEXFFT(data, nby2, -1);
    } else {
        cc = 0.5;
        theta = TWOPI / (double) n;
        /* Numerical Recipes gives a sign error for */
        /* the imaginary part of frequency n/2.     */
        if ((n + 2) % 4)
            data[(n >> 2)].i = -data[(n >> 2)].i;
    }
    /* Prep the trig recursion */
    const int direction = (isign == -1) ? 0 : 1;
    if (cached_n[direction] != n) {
        free(cached_wr[direction]);
        free(cached_wi[direction]);
        cached_wr[direction] = malloc(((n >> 2) + 1) * sizeof(double));
        cached_wi[direction] = malloc(((n >> 2) + 1) * sizeof(double));
        wr = cos(theta);
        wi = sin(theta);
        tmp1 = sin(0.5 * theta);
        wpr = -2.0 * tmp1 * tmp1;
        wpi = wi;
        for (long j = 1; j <= (n >> 2); ++j) {
            cached_wr[direction][j] = wr;
            cached_wi[direction][j] = wi;
            tmp1 = wr;
            wr = tmp1 * wpr - wi * wpi + wr;
            wi = wi * wpr + tmp1 * wpi + wi;
        }
        cached_n[direction] = n;
    }
    il = 1;                     /* n     */
    ih = nby2 - il;             /* N/2-n */
    for (; il <= (n >> 2); il++, ih--) {
        wr = cached_wr[direction][il];
        wi = cached_wi[direction][il];
        h1r = 0.5 * (data[il].r + data[ih].r);
        h1i = 0.5 * (data[il].i - data[ih].i);
        h2r = -cc * (data[il].i + data[ih].i);
        h2i = cc * (data[il].r - data[ih].r);
        h2rwr = h2r * wr;
        h2rwi = h2r * wi;
        h2iwr = h2i * wr;
        h2iwi = h2i * wi;
        data[il].r = h1r + h2rwr - h2iwi;
        data[il].i = h1i + h2iwr + h2rwi;
        data[ih].r = h1r - h2rwr + h2iwi;
        data[ih].i = -h1i + h2iwr + h2rwi;
    }
    if (isign == -1) {
        /* Set data[0].r to Freq 0 value  */
        /* Set data[0].i to Nyquist value */
        tmp1 = data[0].r;
        data[0].r = tmp1 + data[0].i;
        data[0].i = tmp1 - data[0].i;
    } else {
        /* Numerical Recipes gives a sign error for */
        /* the imaginary part of frequency n/2.     */
        if ((n + 2) % 4)
            data[(n >> 2)].i = -data[(n >> 2)].i;
        tmp1 = data[0].r;
        data[0].r = 0.5 * (tmp1 + data[0].i);
        data[0].i = 0.5 * (tmp1 - data[0].i);
        COMPLEXFFT(data, nby2, 1);
        tmp1 = 2.0 / (double) n;
        for (il = 0; il < n; il++)
            idata[il] *= tmp1;
    }
}


