#include "presto.h"
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>

#define MEDIANBINS  200
#define GUARDBINS   (MEDIANBINS / 2)
#define ZAPSEED     1

float calc_median_powers(fcomplex * amplitudes, int numamps)
{
    int ii;
    float *powers, powargr, powargi, med;

    powers = gen_fvect(numamps);
    for (ii = 0; ii < numamps; ii++)
        powers[ii] = POWER(amplitudes[ii].r, amplitudes[ii].i);
    med = median(powers, numamps);
    vect_free(powers);
    return med;
}

fcomplex *get_rawbins(FILE * fftfile, double bin,
                      int numtoget, float *med, long *lobin)
{
    fcomplex *result;
    *lobin = (int) bin - numtoget / 2;
    result = read_fcomplex_file(fftfile, *lobin, numtoget);
    *med = calc_median_powers(result, numtoget);
    return result;
}

static float local_median(FILE * fftfile, fcomplex * fft, long startbin)
{
    float med;

    if (fftfile) {
        fcomplex *data;
        long lodatabin;

        data = get_rawbins(fftfile, startbin + MEDIANBINS / 2,
                           MEDIANBINS, &med, &lodatabin);
        vect_free(data);
    } else {
        med = calc_median_powers(fft + startbin, MEDIANBINS);
    }
    return med;
}

void zapbirds(double lobin, double hibin, long numbins, FILE * fftfile,
              fcomplex * fft, int constamp)
{
    static gsl_rng *rng = NULL;
    long ii, ilobin, ihibin, binstozap, lostart, histart;
    int uselo, usehi, numsides = 0;
    float medpow = 0.0, meanpow, avgamp;
    fcomplex *data;

    ilobin = (long) floor(lobin);
    ihibin = (long) ceil(hibin);
    binstozap = ihibin - ilobin;
    if (binstozap < 1)
        return;

    lostart = ilobin - GUARDBINS - MEDIANBINS;
    histart = ihibin + GUARDBINS;
    uselo = (lostart >= 1);
    usehi = (histart + MEDIANBINS <= numbins);
    if (!uselo && !usehi) {
        printf("\nWarning:  cannot measure the power level around bins "
               "%ld-%ld.  Not zapping them.\n", ilobin, ihibin);
        return;
    }

    if (uselo) {
        medpow += local_median(fftfile, fft, lostart);
        numsides++;
    }
    if (usehi) {
        medpow += local_median(fftfile, fft, histart);
        numsides++;
    }
    medpow /= numsides;
    meanpow = medpow / -log(0.5);
    avgamp = sqrt(meanpow);

    if (fftfile) {
        data = gen_cvect(binstozap);
    } else {
        data = fft + ilobin;
    }

    if (constamp) {
        for (ii = 0; ii < binstozap; ii++) {
            data[ii].r = avgamp;
            data[ii].i = 0.0;
        }
    } else {
        double amp, phase;

        if (rng == NULL) {
            rng = gsl_rng_alloc(gsl_rng_mt19937);
            gsl_rng_set(rng, ZAPSEED);
        }
        for (ii = 0; ii < binstozap; ii++) {
            amp = sqrt(gsl_ran_exponential(rng, meanpow));
            phase = TWOPI * gsl_rng_uniform(rng);
            data[ii].r = amp * cos(phase);
            data[ii].i = amp * sin(phase);
        }
    }

    if (fftfile) {
        chkfileseek(fftfile, ilobin, sizeof(fcomplex), SEEK_SET);
        chkfwrite(data, sizeof(fcomplex), binstozap, fftfile);
        vect_free(data);
    }
}
