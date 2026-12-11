#include "prepfoldzz.h"
#include <gsl/gsl_multifit.h>
#include "cdflib.h"
#include "struchzz.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <stdint.h>
#include <limits.h>
#include <float.h>
#include <fftw3.h>
#include <unistd.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <sys/stat.h>
extern char **environ;

#define ALIGNSIZE 64

static void *alloc_aligned_vector(long length, size_t element_size)
{
    void *ptr = NULL;
    if (length < 0 || (size_t)length > SIZE_MAX / element_size) {
        fprintf(stderr, "Invalid vector allocation length\n");
        exit(EXIT_FAILURE);
    }
    size_t bytes = length > 0 ? (size_t)length * element_size : element_size;
    int error = posix_memalign(&ptr, ALIGNSIZE, bytes);
    if (error != 0) {
        errno = error;
        perror("posix_memalign");
        exit(EXIT_FAILURE);
    }
    return ptr;
}

#ifndef SECPERDAY
#define SECPERDAY 86400.0
#endif

double *gen_dvect(long length)
{
    double *v;

#ifdef USE_FFTW_MALLOC
    v = (double *) fftwf_malloc((size_t) (sizeof(double) * length));
#else
    v = (double *) alloc_aligned_vector(length, sizeof(double));
#endif
    if (!v) {
        perror("\nError in gen_dvect()");
        printf("\n");
        exit(-1);
    }
    return v;
}

void initialize_foldstats(foldstats * stats)
/* Zeroize all of the components of stats */
{
    stats->numdata = 0.0;       /* Number of data bins folded         */
    stats->data_avg = 0.0;      /* Average level of the data bins     */
    stats->data_var = 0.0;      /* Variance of the data bins          */
    stats->numprof = 0.0;       /* Number of bins in the profile      */
    stats->prof_avg = 0.0;      /* Average level of the profile bins  */
    stats->prof_var = 0.0;      /* Variance of the profile bins       */
    stats->redchi = 0.0;        /* Reduced chi-squared of the profile */
}


void switch_f_and_p(double in, double ind, double indd,
                    double *out, double *outd, double *outdd)
/* Convert p, p-dot, and p-dotdot into f, f-dot, */
/* and f-dotdot or vise-versa.                   */
{
    double dtmp;

    *out = 1.0 / in;
    dtmp = in * in;
    if (ind == 0.0)
        *outd = 0.0;
    else
        *outd = -ind / dtmp;
    *outdd = 2.0 * ind * ind / (dtmp * in) - indd / dtmp;
}


double phasedelay2fdot(double phasedelay, double time)
{
    if (time == 0.0)
        return 0.0;
    else
        return 2.0 * phasedelay / (time * time);
}

double switch_pfdot(double pf, double pfdot)
{
    double retval;

    if (pf == 0.0)
        return 0.0;
    else {
        retval = -pfdot / (pf * pf);
        if (retval == -0)
            return 0.0;
        else
            return retval;
    }
}

double phasedelay2fdotdot(double phasedelay, double time)
{
    if (time == 0.0)
        return 0.0;
    else
        return 6.0 * phasedelay / (time * time * time);
}

double dm_from_delay(double delay, double freq_emitted)
/* Return the Dispersion Measure in cm-3 pc, that would     */
/* cause a pulse emitted at frequency 'freq_emitted' to be  */
/* delayed by 'delay' seconds.                              */
{
    if (freq_emitted == 0.0)
        return 0.0;
    else
        return delay * 0.000241 * freq_emitted * freq_emitted;
}

static void subband_bin_shifts(double dm, const prepfoldinfo *search, int *dmdelays)
{
    int ii;
    double *subbanddelays, hif, dopplerhif, hifdelay, rdphase;

    rdphase = search->fold.p1 * search->proflen;

    /*
     * 处理 df < 0 的情况：
     *   - search->lofreq 可能是最高频率
     *   - search->chan_wid 可能为负
     * 这里统一为：
     *   freq_low  = 频带中最低频
     *   freq_high = 频带中最高频
     *   chanwid_abs = 频道宽度的绝对值
     */
    double chanwid_abs = fabs(search->chan_wid);
    double freq_low  = (search->chan_wid >= 0.0)
                        ? search->lofreq
                        : search->lofreq + (search->numchan - 1.0) * search->chan_wid;
    double freq_high = (search->chan_wid >= 0.0)
                        ? search->lofreq + (search->numchan - 1.0) * search->chan_wid
                        : search->lofreq;

    /* 使用最高频率计算 hifdelay（与 PRESTO 行为一致） */
    hif = freq_high;
    dopplerhif = doppler(hif, search->avgvoverc);
    hifdelay = delay_from_dm(dm, dopplerhif);

    /* 为 subband_delays 传入规范化后的最低频和正的频道宽度 */
    /* subband_delays() walks upward from the lowest channel, so it needs the
     * POSITIVE channel width.  Passing the signed search->chan_wid here undid
     * the freq_low/freq_high normalisation above and produced wrong subband
     * delays (hence a wrong best DM) whenever chan_wid < 0. */
    subbanddelays = subband_delays(search->numchan, search->nsub, dm,
                                   freq_low, chanwid_abs,
                                   search->avgvoverc);

    for (ii = 0; ii < search->nsub; ii++) {
        /*
         * 注意：C 语言对负数取模会得到负值，这会导致后续 combine_subbands
         * 中出现负的延迟，从而产生负的索引（ptindex < 0）并触发段错误。
         * 这里显式地将延迟规范到 [0, proflen) 区间。
         */
        int phase_delay = NEAREST_INT((subbanddelays[ii] - hifdelay) * rdphase);
        phase_delay %= search->proflen;
        if (phase_delay < 0)
            phase_delay += search->proflen;
        dmdelays[ii] = phase_delay;
    }
    vect_free(subbanddelays);
}

void correct_subbands_for_DM(double dm, prepfoldinfo *search,
                             double *ddprofs, foldstats *ddstats)
{
    int *dmdelays = gen_ivect(search->nsub);
    subband_bin_shifts(dm, search, dmdelays);
    combine_subbands(search->rawfolds, search->stats, search->npart,
                     search->nsub, search->proflen, dmdelays, ddprofs, ddstats);
    vect_free(dmdelays);
}

static inline void add_shifted_subband(double *restrict output, const double *restrict input,
                                       int nbin, int shift)
{
    const int split = nbin - shift;
    for (int bin = 0; bin < split; ++bin)
        output[bin] += input[shift + bin];
    for (int bin = 0; bin < shift; ++bin)
        output[split + bin] += input[bin];
}

#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target_clones("avx2", "default")))
#endif
static void combine_subbands_dm_tile(const double *restrict rawfolds,
                                     const foldstats *restrict ddstats,
                                     const int *restrict shifts,
                                     int nsub, int npart, int nbin, int ndm,
                                     double *restrict profiles)
{
    const size_t part_stride = (size_t)ndm * nbin;
    memset(profiles, 0, npart * part_stride * sizeof(*profiles));
    for (int part = 0; part < npart; ++part) {
        if (ddstats[part].numdata <= 0.0)
            continue;
        for (int sub = 0; sub < nsub; ++sub) {
            const double *input = rawfolds + ((size_t)part * nsub + sub) * nbin;
            for (int dm = 0; dm < ndm; ++dm) {
                double *output = profiles + part * part_stride + (size_t)dm * nbin;
                const int shift = shifts[(size_t)sub * ndm + dm];
                add_shifted_subband(output, input, nbin, shift);
            }
        }
    }
}

static void plot_dm_curve(prepfoldinfo *search, const double *dms, int numdms,
                          double *ddprofs, foldstats *ddstats,
                          double *delays, double *currentprof, float chifact, float *dmchi)
{
    /* Reuse each raw subband across nearby trials. Each DM still accumulates
       subbands and then subintegrations in the original floating-point order.
       The combined statistics depend on neither the DM nor its rotations. */
    enum { tile_size = 8 };
    const int nsub = search->nsub;
    const long trial_stride = (long)search->npart * search->proflen;
    int *shifts = gen_ivect((long)nsub * tile_size);
    int *one_dm = gen_ivect(nsub);
    double *profiles = gen_dvect(tile_size * trial_stride);
    for (int first = 0; first < numdms; first += tile_size) {
        const int remaining = numdms - first;
        const int ndm = remaining < tile_size ? remaining : tile_size;
        for (int dm = 0; dm < ndm; ++dm) {
            subband_bin_shifts(dms[first + dm], search, one_dm);
            for (int sub = 0; sub < nsub; ++sub)
                shifts[(size_t)sub * ndm + dm] = one_dm[sub];
        }
        combine_subbands_dm_tile(search->rawfolds, ddstats, shifts,
                                 nsub, search->npart, search->proflen, ndm, profiles);
        for (int dm = 0; dm < ndm; ++dm) {
            foldstats stats;
            for (int part = 0; part < search->npart; ++part) {
                const size_t row = (size_t)part * ndm + dm;
                memcpy(ddprofs + (size_t)part * search->proflen,
                       profiles + row * search->proflen, search->proflen * sizeof(*profiles));
            }
            combine_profs(ddprofs, ddstats, search->npart,
                          search->proflen, delays, currentprof, &stats);
            dmchi[first + dm] = stats.redchi * chifact;
        }
    }
    vect_free(profiles);
    vect_free(one_dm);
    vect_free(shifts);
}

double doppler(double freq_observed, double voverc)
/* This routine returns the frequency emitted by a pulsar */
/* (in MHz) given that we observe the pulsar at frequency */
/* freq_observed (MHz) while moving with radial velocity  */
/* (in units of v/c) of voverc wrt the pulsar.            */
{
    return freq_observed * (1.0 + voverc);
}

double delay_from_dm(double dm, double freq_emitted)
/* Return the delay in seconds caused by dispersion, given  */
/* a Dispersion Measure (dm) in cm-3 pc, and the emitted    */
/* frequency (freq_emitted) of the pulsar in MHz.           */
{
    if (freq_emitted == 0.0)
        return 0.0;
    else
        return dm / (0.000241 * freq_emitted * freq_emitted);
}

double *subband_delays(int numchan, int numsubbands, double dm,
                       double lofreq_low, double chanwidth_signed, double voverc)
/* Return delays (sec) for the highest-frequency channel of each subband. */
{
    int chan_per_subband = numchan / numsubbands;
    double chan_abs = fabs(chanwidth_signed);
    double freq_low = lofreq_low;  /* 已规范化为最低频 */
    double freq_high_total = freq_low + (numchan - 1.0) * chan_abs;

    double *delays = gen_dvect(numsubbands);

    /* 数据索引到物理频率的映射：
     * 若 chanwidth_signed >= 0：data idx 0 -> lowest freq
     * 若 chanwidth_signed < 0 ：data idx 0 -> highest freq
     */
    for (int i = 0; i < numsubbands; i++) {
        int idx_high;
        if (chanwidth_signed >= 0.0) {
            /* 升频：子带最高频在子带末尾 */
            idx_high = (i + 1) * chan_per_subband - 1;
        } else {
            /* 降频：子带最高频在子带开头 */
            idx_high = i * chan_per_subband;
        }

        double freq;
        if (chanwidth_signed >= 0.0) {
            freq = freq_low + idx_high * chan_abs;
        } else {
            /* 降频：data idx 映射到物理频率需从高端反算 */
            freq = freq_low + (numchan - 1 - idx_high) * chan_abs;
        }

        delays[i] = delay_from_dm(dm, doppler(freq, voverc));
    }

    return delays;
}

double *dedisp_delays(int numchan, double dm, double lofreq,
                      double chanwidth, double voverc)
/* Return an array of delays (sec) for dedispersing 'numchan'    */
/* channels at a DM of 'dm'.  'lofreq' is the center frequency   */
/* in MHz of the lowest frequency channel.  'chanwidth' is the   */
/* width in MHz of each channel.  'voverc' is the observatory's  */
/* velocity towards or away from the source.  This is to adjust  */
/* the frequencies for doppler effects (for no correction use    */
/* voverc=0).  The returned array is allocated by this routine.  */
{
    int ii;
    double *delays, freq;

    /* 期望：lofreq 为最低频，chanwidth 为正（升频） */
    delays = gen_dvect(numchan);
    for (ii = 0; ii < numchan; ii++) {
        freq = doppler(lofreq + ii * chanwidth, voverc);
        delays[ii] = delay_from_dm(dm, freq);
    }
    return delays;
}

#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target_clones("avx2", "default")))
#endif
void combine_subbands(double *restrict inprofs, foldstats *restrict stats,
                      int numparts, int numsubbands, int proflen,
                      int *restrict delays, double *restrict outprofs,
                      foldstats *restrict outprofstats)
/* Combine 'nparts' sets of 'numsubbands' profiles, each of length     */
/* 'proflen' into a 'nparts' de-dispersed profiles.  The de-dispersion */
/* uses the 'delays' (of which there are 'numsubbands' many) to        */
/* show how many bins to shift each profile to the right.  Only        */
/* positive numbers may be used (left shifts may be accomplished using */
/* the shift modulo 'proflen').  The 'stats' about the profiles are    */
/* combined as well and the combined stats are returned in             */
/* 'outprofstats'. All arrays must be pre-allocated.                   */
{
    int ii, jj;

    /* Set the output profiles and statistics to 0.0 */

    for (ii = 0; ii < numparts * proflen; ii++)
        outprofs[ii] = 0.0;
    for (ii = 0; ii < numparts; ii++) {
        initialize_foldstats(&(outprofstats[ii]));
        outprofstats[ii].numprof = stats[0].numprof;
    }
    /* Combine the profiles */

    for (ii = 0; ii < numparts; ii++) { /* Step through parts */
        double *const output = outprofs + (size_t)ii * proflen;
        const size_t statindex = (size_t)ii * numsubbands;
        outprofstats[ii].numdata += stats[statindex].numdata;
        for (jj = 0; jj < numsubbands; jj++) {  /* Step through subbands */
            const double *const input = inprofs + (statindex + jj) * proflen;
            add_shifted_subband(output, input, proflen, delays[jj]);

            /* Update the foldstats */

            outprofstats[ii].data_avg += stats[statindex + jj].data_avg;
            outprofstats[ii].data_var += stats[statindex + jj].data_var;
            outprofstats[ii].prof_avg += stats[statindex + jj].prof_avg;
            outprofstats[ii].prof_var += stats[statindex + jj].prof_var;
        }
    }
}


double fdotdot2phasedelay(double fdotdot, double time)
{
    double retval;

    retval = fdotdot * time * time * time / 6.0;
    if (retval == -0)
        return 0.0;
    else
        return retval;
}

double fdot2phasedelay(double fdot, double time)
{
    double retval;

    retval = fdot * time * time / 2.0;
    if (retval == -0)
        return 0.0;
    else
        return retval;
}

void combine_profs(double *profs, foldstats * instats, int numprofs,
                   int proflen, double *delays, double *outprof,
                   foldstats * outstats)
/* Combine a series of 'numprofs' profiles, each of length 'proflen',   */
/* into a single profile of length 'proflen'.  The profiles are         */
/* summed after the appropriate 'delays' are added to each profile.     */
/* The result is a profile in 'outprof' (which must be pre-allocated)   */
/* The input stats in 'instats' are combined and placed in 'outstats'   */
{
    int ii, jj, kk, index = 0, offset, used = 0;

    /* Initiate the output statistics */
    initialize_foldstats(outstats);
    outstats->numprof = proflen;

    /* Set the output array to zeros */
    for (ii = 0; ii < proflen; ii++)
        outprof[ii] = 0.0;

    /* Loop over the profiles */
    for (ii = 0; ii < numprofs; ii++) {
        if (instats[ii].numdata <= 0.0) {
            index += proflen;
            continue;
        }

        /* Convert the delay into a nonnegative shift to the right. */
        double shift = fmod(-delays[ii], proflen);
        if (shift < 0.0) shift += proflen;
        offset = (int) (shift + 0.5);

        /* Sum the profiles */
        for (jj = 0, kk = proflen - offset; jj < offset; jj++, kk++, index++)
            outprof[kk] += profs[index];
        for (kk = 0; jj < proflen; jj++, kk++, index++)
            outprof[kk] += profs[index];

        /* Update the output statistics structure */
        outstats->numdata += instats[ii].numdata;
        outstats->data_avg += instats[ii].data_avg;
        outstats->data_var += instats[ii].data_var;
        outstats->prof_avg += instats[ii].prof_avg;
        outstats->prof_var += instats[ii].prof_var;
        used++;
    }

    /* Profile information gets added together, but */
    /* data set info gets averaged together.        */

    if (used > 0) {
        outstats->data_avg /= used;
        outstats->data_var /= used;
    }

    /* Calculate the reduced chi-squared */
    if (outstats->prof_var > 0.0 && proflen > 1)
        outstats->redchi = chisqr(outprof, proflen, outstats->prof_avg,
                                  outstats->prof_var) / (proflen - 1.0);
    else
        outstats->redchi = 0.0;
}

double chisqr(double *data, int numdata, double avg, double var)
/* Calculates the chi-square of the 'data' which has average */
/* 'avg', and variance 'var'.                                */
{
    double dtmp, chitmp, chixmeas = 0.0;
    int ii;

    for (ii = 0; ii < numdata; ii++) {
        dtmp = data[ii];
        chitmp = dtmp - avg;
        chixmeas += (chitmp * chitmp);
    }
    return chixmeas / var;
}

void fold_errors(double *prof, int proflen, double dt, double N,
                 double datavar, double p, double pd, double pdd,
                 double *perr, double *pderr, double *pdderr)
/* Calculate estimates for the errors in period p-dot and    */
/* p-dotdot using Middleditch's error formula.  The routine  */
/* calculates the errors for each Fourier harmonic present   */
/* in the profile that is significant.  Then it combines     */
/* the errors for the harmonics into an error for the        */
/* fundamental.                                              */
/*   Arguments:                                              */
/*      'prof' is and array pointing to the profile          */
/*      'proflen' is the number of bins in 'prof'            */
/*      'dt' is the sample interval of the original data     */
/*      'N' is the total number of points folded             */
/*      'datavar' is the variance of the original data       */
/*      'p' is the folding period                            */
/*      'pd' is the folding period derivative                */
/*      'pdd' is the folding period 2nd derivative          */
/*      'perr' is the returned period standard deviation     */
/*      'pderr' is the returned p-dot standard deviation     */
/*      'pdderr' is the returned p-dotdot standard deviation */
{
    int ii, gotone = 0;
    double T, pwr, norm, sigpow = 2.7, r2, r4, z2, sr2, sz2, errvar = 0.0;
    double err, r, z, w, pwrfact = 0.0, pwrerr = 0.0, rerr, zerr, werr, dtmp;
    double rerrn = 0.0, zerrn = 0.0, werrn = 0.0, rerrd = 0.0, zerrd = 0.0, werrd =
        0.0;
    double dt_per_bin = p / proflen / dt;
    float powargr, powargi;
    fcomplex *fftprof;

    /* Total length in time of data set */

    T = N * dt;

    /* Convert p, pd, and pdd into r, z, and w */

    r = T / p;
    z = -pd * r * r;
    if (pdd == 0.0)
        w = 0.0;
    else
        w = 2.0 * z * z / r - pdd * r * r * T;

    // Calculate the normalization constant which converts the raw powers into
    // normalized powers -- just as if we had FFTd the full data set.  This
    // needs to be corrected for the fact that prepfold's folding algorithm
    // causes neighboring bins to be slightly correlated (and therefore have
    // less variance than it should).

    norm = 1.0 / (N * datavar / DOF_corr(dt_per_bin));

    /* Place the profile into a complex array */

    fftprof = gen_cvect(proflen);
    for (ii = 0; ii < proflen; ii++) {
        fftprof[ii].r = (float) prof[ii];
        fftprof[ii].i = 0.0;
    }

    /* FFT the profile */

    COMPLEXFFT(fftprof, proflen, -1);

    /* Step through the powers and find the significant ones.  */
    /* Estimate the error of the fundamental using each one.   */
    /* Combine these errors into a unified error of the freq.  */
    /* Note:  In our case the errors are the data points and   */
    /*        we are combining them using a weighted mean.     */
    /*        The weights come from the fact that the powers   */
    /*        have a measurements error = sqrt(2 * P).  This   */
    /*        causes an error in our estimates of rerr.        */

    for (ii = 1; ii < proflen / 2; ii++) {
        pwr = POWER(fftprof[ii].r, fftprof[ii].i) * norm;
        pwrerr = sqrt(2.0 * pwr);
        pwrfact = 1.0 / (sqrt(pwr) * ii);
        if (pwr > sigpow) {
            gotone = 1;
            /* r error */
            err = 0.38984840062 * pwrfact;
            errvar = err / pwrerr;
            errvar = errvar * errvar;
            rerrn += err / errvar;
            rerrd += 1.0 / errvar;
            /* z error */
            err = 3.01975272627 * pwrfact;
            errvar = err / pwrerr;
            errvar = errvar * errvar;
            zerrn += err / errvar;
            zerrd += 1.0 / errvar;
            /* w error */
            err = 19.5702343923 * pwrfact;
            errvar = err / pwrerr;
            errvar = errvar * errvar;
            werrn += err / errvar;
            werrd += 1.0 / errvar;
        }
    }

    if (gotone) {

        /* Calculate the standard deviations */

        rerr = rerrn / rerrd;
        zerr = zerrn / zerrd;
        werr = werrn / werrd;

        /* Help protect against really low significance profiles.  */
        /* And note that this is probably _underestimating_ the    */
        /* errors in this case...                                  */

    } else {
        rerr = 0.5;
        zerr = 7.8;
        werr = 50.2;
    }

    /* Some useful values */

    r2 = r * r;
    sr2 = rerr * rerr;
    r4 = r2 * r2;
    z2 = z * z;
    sz2 = zerr * zerr;
    dtmp = r * w - 3.0 * z2;

    /* Convert the standard deviations to periods */

    *perr = T * rerr / r2;
    *pderr = sqrt(4.0 * z2 * sr2 / (r4 * r2) + sz2 / r4);
    *pdderr = sqrt((werr * werr * r4 + 16 * z2 * sz2 * r2 +
                    4.0 * dtmp * dtmp * sr2) / (r4 * r4 * T * T));

    /* Free our FFT array */

    vect_free(fftprof);
}

double DOF_corr(double dt_per_bin)
// Return a multiplicative correction for the effective number of degrees of
// freedom in the chi^2 measurement resulting from a pulse profile folded by
// PRESTO's fold() function (i.e. prepfold).  This is required because there are
// correlations between the bins caused by the way that prepfold folds data
// (i.e. treating a sample as finite duration and smearing it over potentially
// several bins in the profile as opposed to instantaneous and going into just
// one profile bin).  The correction is semi-analytic (thanks to Paul Demorest
// and Walter Brisken) but the values for 'power' and 'factor' have been
// determined from Monte Carlos.  The correction is good to a fractional error
// of less than a few percent as long as dt_per_bin is > 0.5 or so (which it
// usually is for pulsar candidates).  There is a very minimal number-of-bins
// dependence, which is apparent when dt_per_bin < 0.7 or so.  dt_per_bin is the
// width of a profile bin in samples (a float), and so for prepfold is pulse
// period / nbins / sample time.  Note that the sqrt of this factor can be used
// to 'inflate' the RMS of the profile as well, for radiometer eqn flux density
// estimates, for instance (newrms = oldrms / sqrt(DOF_corr)).
{
    double power = 1.806;       // From Monte Carlos
    double factor = 0.96;       // From Monte Carlos
    return dt_per_bin * factor * pow(1.0 + pow(dt_per_bin, power), -1.0 / power);
}

int nice_output_2(char *output, double val, double err, int len)
/* Generates a string in "output" of length len with "val" rounded  */
/*   to the appropriate decimal place and the error in parenthesis  */
/*   as in scientific journals.  The error has 2 decimal places.    */
/* Note:  len should be ~ 20 to show full double precision          */
/*   if the base 10 exponent of the error needs to be shown.        */
/*   If len == 0, left-justified minimum length string is returned. */
/*   If len > 0, the string returned has is right justified.        */
{
    int errexp, errval, outexp, valexp, tmp;
    double rndval, outmant;
    char temp[50];

    sprintf(temp, "There is a problem with 'nice_output2()'.\n");
    if (fabs(err) == 0.0) {
        errexp = 0;
    } else {
        errexp = (int) floor(log10(fabs(err)));
    }

    /* 2 digit error value: */

    errval = (int) floor(fabs(err) * pow(10.0, (double) (-errexp + 1))
                         + DBLCORRECT + 0.5);
    if (errval == 100) {
        errval = 10;
        errexp++;
    }

    /* val rounded to the appropriate decimal place due to err: */

    rndval = pow(10.0, (double) (errexp - 1)) *
        floor(val * pow(10.0, (double) (-errexp + 1)) + 0.5);

    /* Base 10 exponent of output value: */

    if (rndval == 0.0)
        outexp = 0;
    else
        outexp = (int) floor(log10(fabs(rndval)));

    /* Base 10 exponent of original value: */

    if (val == 0.0)
        valexp = 0;
    else
        valexp = (int) floor(log10(fabs(val)));

    /* Signed base 10 mantissa of output value: */

    outmant = rndval * pow(10.0, (double) (-outexp));
    if (outexp < -4) {
        tmp = outexp - errexp + 1;
        if (tmp < 2) {
            if (tmp == 0) {
                sprintf(temp, "% .1f(%d.%d)x10^%d", outmant / 10,
                        errval / 10, errval % 10, outexp + 1);
            } else
                sprintf(temp, "% .1f(%d.%d)x10^%d", outmant,
                        errval / 10, errval % 10, outexp);
        } else
            sprintf(temp, "% .*f(%.2d)x10^%d", tmp, outmant, errval, outexp);
    } else if (errexp - valexp > 1 && (errexp != 0 && errexp != 1)) {
        sprintf(temp, "0.0(%d.%d)x10^%d", errval / 10, errval % 10, errexp);
    } else if (errexp == 0) {
        if (fabs(rndval) < 0.1)
            rndval = fabs(rndval);
        sprintf(temp, "% .1f(%d.%d)", rndval, errval / 10, errval % 10);
    } else if (errexp < 0) {
        if (fabs(rndval) * pow(10.0, (double) (-errexp + 1)) < 0.1)
            rndval = fabs(rndval);
        if (fabs(rndval) <= DBLCORRECT && errexp < -4) {
            sprintf(temp, "0.0(%d.%d)x10^%d", errval / 10, errval % 10, errexp);
        } else {
            sprintf(temp, "% .*f(%.2d)", -errexp + 1, rndval, errval);
        }
    } else if (errexp - outexp == 0) {
        if (errexp == 1) {
            sprintf(temp, "% d(%.2d)", (int) rndval, errval);
        } else
            sprintf(temp, "% .1f(%d.%d)x10^%d", outmant, errval / 10,
                    errval % 10, errexp);
    } else if (errexp - outexp == 1) {
        if (fabs(outmant) < 0.99999999999999)
            outmant = fabs(outmant);
        sprintf(temp, "% .1f(%d.%d)x10^%d", outmant / 10.0, errval / 10,
                errval % 10, errexp);
    } else if ((errexp > 1 && outexp > 1) && errexp - outexp <= -1) {
        sprintf(temp, "% .*f(%.2d)x10^%d", outexp - errexp + 1, outmant,
                errval, outexp);
    } else if (errexp == 1 && outexp > 0) {
        sprintf(temp, "% d(%.2d)", (int) rndval, errval);
    } else {
        printf("This is an undefined condition in nice_output2().\n");
        exit(1);
    }

    if (len == 0) {             /* Left-justify  */
        sprintf(output, "%s", temp);
    } else {                    /* Right-justify with a length of len */
        sprintf(output, "%*s", len, temp);
    }
    return strlen(output);
}


static size_t read_pfd_data(void *data, size_t size, size_t count, FILE *file)
{
    size_t read = fread(data, size, count, file);
    if (read != count) {
        fprintf(stderr, "Incomplete PFD read\n");
        exit(EXIT_FAILURE);
    }
    return read;
}

static void transfer_pfd_header(prepfoldinfo *in, FILE *file, int writing)
{
    size_t (*transfer)(void *, size_t, size_t, FILE *) = writing ? chkfwrite : read_pfd_data;
    int *dimensions[] = {&in->numdms, &in->numperiods, &in->numpdots, &in->nsub,
                         &in->npart, &in->proflen, &in->numchan, &in->pstep,
                         &in->pdstep, &in->dmstep, &in->ndmfact, &in->npfact};
    for (int i = 0; i < 12; ++i)
        transfer(dimensions[i], sizeof(int), 1, file);

    char **strings[] = {&in->filenm, &in->candnm, &in->telescope, &in->pgdev};
    for (int i = 0; i < 4; ++i) {
        int length = writing ? (int)strlen(*strings[i]) : 0;
        transfer(&length, sizeof(int), 1, file);
        if (!writing) {
            if (length < 0 || length > PATH_MAX + 4) {
                fprintf(stderr, "Invalid PFD string length\n");
                exit(EXIT_FAILURE);
            }
            *strings[i] = calloc((size_t)length + 1, 1);
            if (!*strings[i]) { perror("Allocating PFD string"); exit(EXIT_FAILURE); }
        }
        if (length) transfer(*strings[i], 1, length, file);
    }
    transfer(in->rastr, 1, sizeof(in->rastr), file);
    transfer(in->decstr, 1, sizeof(in->decstr), file);

    // The PRESTO spin record starts with a float and four padding bytes.
    void *parameters[] = {&in->dt, &in->startT, &in->endT, &in->tepoch, &in->bepoch,
                          &in->avgvoverc, &in->lofreq, &in->chan_wid, &in->bestdm,
                          &in->topo, &in->topo.p1, &in->topo.p2, &in->topo.p3,
                          &in->bary, &in->bary.p1, &in->bary.p2, &in->bary.p3,
                          &in->fold, &in->fold.p1, &in->fold.p2, &in->fold.p3,
                          &in->orb.p, &in->orb.e, &in->orb.x, &in->orb.w,
                          &in->orb.t, &in->orb.pd, &in->orb.wd};
    for (size_t i = 0; i < sizeof(parameters) / sizeof(parameters[0]); ++i)
        transfer(parameters[i], sizeof(double), 1, file);
}

void write_prepfoldinfo(prepfoldinfo *in, char *filename)
{
    /* PRESTO show_pfd uses the stored device name to write its diagnostics.
       Store only the basename so a moved PFD can be plotted in the current
       directory.  Keep the full device path in memory for immediate plotting. */
    const char *name = strrchr(filename, '/');
    name = name ? name + 1 : filename;
    size_t device_length = strlen(name) + sizeof(".ps/CPS");
    char *device = malloc(device_length);
    if (!device) { perror("Allocating PFD plot device"); exit(EXIT_FAILURE); }
    snprintf(device, device_length, "%s.ps/CPS", name);
    prepfoldinfo header = *in;
    header.pgdev = device;

    FILE *outfile = chkfopen(filename, "wb");
    transfer_pfd_header(&header, outfile, 1);
    free(device);
    chkfwrite(in->dms, sizeof(double), in->numdms, outfile);
    chkfwrite(in->periods, sizeof(double), in->numperiods, outfile);
    chkfwrite(in->pdots, sizeof(double), in->numpdots, outfile);
    chkfwrite(in->rawfolds, sizeof(double), in->nsub *
              in->npart * in->proflen, outfile);
    chkfwrite(in->stats, sizeof(foldstats), in->nsub * in->npart, outfile);
    
    fclose(outfile);
}

void load_plot_pfd(prepfoldinfo *in, char *filename)
{
    FILE *file = chkfopen(filename, "rb");
    transfer_pfd_header(in, file, 0);
    if (in->nsub < 1 || in->npart < 1 || in->proflen < 2 ||
        in->numdms < 1 || in->numperiods < 1 || in->numpdots != in->numperiods ||
        in->numperiods > INT_MAX / in->numpdots ||
        (size_t)in->nsub * in->npart > (size_t)INT_MAX / in->proflen) {
        fprintf(stderr, "Invalid PFD dimensions: %s\n", filename);
        exit(EXIT_FAILURE);
    }
    size_t slices = (size_t)in->nsub * in->npart;
    size_t bins = slices * in->proflen;
    size_t bytes = (bins + in->numdms + in->numperiods + in->numpdots) * sizeof(double)
                   + slices * sizeof(foldstats);
    long offset = ftell(file);
    struct stat file_info;
    if (offset < 0 || fstat(fileno(file), &file_info) != 0 ||
        file_info.st_size < offset || (size_t)(file_info.st_size - offset) != bytes) {
        fprintf(stderr, "Invalid PFD payload length: %s\n", filename);
        exit(EXIT_FAILURE);
    }
    in->dms = gen_dvect(in->numdms);
    in->periods = gen_dvect(in->numperiods);
    in->pdots = gen_dvect(in->numpdots);
    in->rawfolds = gen_dvect(bins);
    in->stats = malloc(slices * sizeof(foldstats));
    if (!in->stats) { perror("Allocating PFD statistics"); exit(EXIT_FAILURE); }
    read_pfd_data(in->dms, sizeof(double), in->numdms, file);
    read_pfd_data(in->periods, sizeof(double), in->numperiods, file);
    read_pfd_data(in->pdots, sizeof(double), in->numpdots, file);
    read_pfd_data(in->rawfolds, sizeof(double), bins, file);
    read_pfd_data(in->stats, sizeof(foldstats), slices, file);
    fclose(file);
}

void delete_prepfoldinfo(prepfoldinfo * in)
/* Free all dynamic arrays in the prepfold array */
{
    vect_free(in->rawfolds);
    vect_free(in->dms);
    vect_free(in->periods);
    vect_free(in->pdots);
    vect_free(in->parttimes);
    free(in->stats);
    free(in->pgdev);
}

void shift_prof(double *prof, int proflen, int shift, double *outprof)
/* Rotates a profile 'prof' by an integer 'shift' places.    */
/* If 'shift' < 0 then shift left, 'shift' > 0, shift right. */
/* Place the shifted  profile in 'outprof'.                  */
{
    int wrap = 0, nowrap = 0;

    wrap = shift % proflen;

    if (prof == outprof) {
        double *tmpprof;
        /* no shift */
        if (wrap == 0) {
            return;
            /* Convert a left shift into the equivalent right shift */
        } else if (wrap < 0)
            wrap += proflen;
        /* Perform a right shift */
        nowrap = proflen - wrap;
        tmpprof = gen_dvect(proflen);
        memcpy(tmpprof, prof + nowrap, wrap * sizeof(double));
        memcpy(tmpprof + wrap, prof, nowrap * sizeof(double));
        memcpy(outprof, tmpprof, proflen * sizeof(double));
        vect_free(tmpprof);
    } else {
        /* no shift */
        if (wrap == 0) {
            memcpy(outprof, prof, proflen * sizeof(double));
            return;
            /* Convert a left shift into the equivalent right shift */
        } else if (wrap < 0)
            wrap += proflen;
        /* Perform a right shift */
        nowrap = proflen - wrap;
        memcpy(outprof, prof + nowrap, wrap * sizeof(double));
        memcpy(outprof + wrap, prof, nowrap * sizeof(double));
    }
}

static void drotate(double *data, long numbins, double bins_to_left)
/* Rotates a vector by bins_to_left places to the left (fractional OK). */
{
    double *tmp, lopart, hipart, intpart;
    long i, index;

    bins_to_left = fmod(bins_to_left, (double) numbins);
    if (bins_to_left < 0.0)
        bins_to_left += numbins;
    tmp = gen_dvect(numbins);
    lopart = modf(bins_to_left, &intpart);
    hipart = 1.0 - lopart;
    index = (long) floor(intpart + 1.0E-20);
    for (i = 0; i < numbins; i++)
        tmp[i] = hipart * data[(index + i) % numbins] +
            lopart * data[(index + i + 1) % numbins];
    memcpy(data, tmp, sizeof(double) * numbins);
    vect_free(tmp);
}

double chi2_logp(double chi2, double dof)
/* Return the natural log probability corresponding to a chi^2 value */
/* of chi2 given dof degrees of freedom. */
{
    double logp;

    if (chi2 <= 0.0) {
        return -INFINITY;
    }

    if (chi2 / dof > 15.0 || (dof > 150 && chi2 / dof > 6.0)) {
        // printf("Using asymtotic expansion...\n");
        // Use some asymtotic expansions for the chi^2 distribution
        //   this is eqn 26.4.19 of A & S
        logp = log_asymtotic_incomplete_gamma(0.5 * dof, 0.5 * chi2) -
            log_asymtotic_gamma(0.5 * dof);
    } else {
        int which, status;
        double p, q, bound, df = dof, x = chi2;

        which = 1;
        status = 0;
        /* Determine the basic probability */
        cdfchi(&which, &p, &q, &x, &df, &status, &bound);
        if (status) {
            printf("\nError in cdfchi() (chi2_logp()):\n");
            printf("   status = %d, bound = %g\n", status, bound);
            printf("   p = %g, q = %g, x = %g, df = %g\n\n", p, q, x, df);
            exit(1);
        }
        // printf("p = %.3g  q = %.3g\n", p, q);
        logp = log(q);
    }
    return logp;
}

double log_asymtotic_incomplete_gamma(double a, double z)
/*
  log_asymtotic_incomplete_gamma(double a, double z):
      Return the natural log of the incomplete gamma function in
          its asymtotic limit as z->infty.  This is from Abramowitz
          and Stegun eqn 6.5.32.
*/
{
    double x = 1.0, newxpart = 1.0, term = 1.0;
    int ii = 1;

    while (fabs(newxpart) > 1e-15) {
        term *= (a - ii);
        newxpart = term / pow(z, ii);
        x += newxpart;
        ii += 1;
    }
    return (a - 1.0) * log(z) - z + log(x);
}

double log_asymtotic_gamma(double z)
/*
  log_asymtotic_gamma(double z):
      Return the natural log of the gamma function in its asymtotic limit
          as z->infty.  This is from Abramowitz and Stegun eqn 6.1.41.
*/
{
    double x, y;

    x = (z - 0.5) * log(z) - z + 0.91893853320467267;
    y = 1.0 / (z * z);
    x += (((-5.9523809523809529e-4 * y
            + 7.9365079365079365079365e-4) * y
           - 2.7777777777777777777778e-3) * y + 8.3333333333333333333333e-2) / z;
    return x;
}

double equivalent_gaussian_sigma(double logp)
/* Return the approximate significance in Gaussian sigmas */
/* corresponding to a natural log probability logp        */
{
    double x;

    if (logp < -600.0) {
        x = extended_equiv_gaussian_sigma(logp);
    } else {
        int which, status;
        double p, q, bound, mean = 0.0, sd = 1.0;
        q = exp(logp);
        p = 1.0 - q;
        which = 2;
        status = 0;
        /* Convert to a sigma */
        cdfnor(&which, &p, &q, &x, &mean, &sd, &status, &bound);
        if (status) {
            if (status == -2) {
                x = 0.0;
            } else if (status == -3) {
                x = 38.5;
            } else {
                printf("\nError in cdfnor() (candidate_sigma()):\n");
                printf("   status = %d, bound = %g\n", status, bound);
                printf("   p = %g, q = %g, x = %g, mean = %g, sd = %g\n\n",
                       p, q, x, mean, sd);
                exit(1);
            }
        }
    }
    if (x < 0.0)
        return 0.0;
    else
        return x;
}

double extended_equiv_gaussian_sigma(double logp)
/*
  extended_equiv_gaussian_sigma(double logp):
      Return the equivalent gaussian sigma corresponding to the 
          natural log of the cumulative gaussian probability logp.
          In other words, return x, such that Q(x) = p, where Q(x)
          is the cumulative normal distribution.  This version uses
          the rational approximation from Abramowitz and Stegun,
          eqn 26.2.23.  Using the log(P) as input gives a much
          extended range.
*/
{
    double t, num, denom;

    t = sqrt(-2.0 * logp);
    num = 2.515517 + t * (0.802853 + t * 0.010328);
    denom = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
    return t - num / denom;
}



float estimate_offpulse_redchi2(double *inprofs, foldstats * stats,
                                int numparts, int numsubbands,
                                int proflen, int numtrials, double dofeff)
// Randomly offset each pulse profile in a .pfd data square or cube
// and combine them to estimate a "true" off-pulse level.  Do this
// numtrials times in order to improve the statistics.  Return the
// inverse of the average of the off-pulse reduced-chi^2 (i.e. the
// correction factor).  dofeff is the effective number of DOF as
// returned by DOF_corr().
{
    int ii, jj, kk, offset, trialnum, phsindex, statindex;
    float *chis;
    double chi_avg, chi_var, redchi;
    double prof_avg, prof_var, *prof_ptr, *sumprof;

    sumprof = gen_dvect(proflen);
    chis = gen_fvect(numtrials);

    for (trialnum = 0; trialnum < numtrials; trialnum++) {
        // Initialize the summed profile
        int used = 0;
        for (ii = 0; ii < proflen; ii++)
            sumprof[ii] = 0.0;
        prof_avg = 0.0;
        prof_var = 0.0;
        prof_ptr = inprofs;
        for (ii = 0; ii < numparts; ii++) {     // parts
            for (jj = 0; jj < numsubbands; jj++) {      // subbands
                statindex = ii * numsubbands + jj;
                if (stats[statindex].numdata <= 0.0) {
                    prof_ptr += proflen;
                    continue;
                }
                offset = random() % proflen;
                phsindex = 0;
                for (kk = offset; kk < proflen; kk++, phsindex++)       // phases
                    sumprof[phsindex] += prof_ptr[kk];
                for (kk = 0; kk < offset; kk++, phsindex++)     // phases
                    sumprof[phsindex] += prof_ptr[kk];
                prof_ptr += proflen;
                prof_avg += stats[statindex].prof_avg;
                prof_var += stats[statindex].prof_var;
                used++;
            }
        }
        /* Calculate the current chi-squared */
        if (used > 0 && prof_var > 0.0)
            redchi = chisqr(sumprof, proflen, prof_avg, prof_var) / dofeff;
        else
            redchi = 0.0;
        chis[trialnum] = (float) redchi;
    }
    avg_var(chis, numtrials, &chi_avg, &chi_var);
    vect_free(chis);
    vect_free(sumprof);
    if (chi_avg > 0.0)
        return 1.0 / chi_avg;
    return 1.0;
}

void avg_var(float *x, int n, double *mean, double *var)
/* For a float vector, *x, of length n, this routine  */
/* returns the mean and variance of *x.               */
{
    long i;
    double an = 0.0, an1 = 0.0, dx;

    /*  Modified (29 June 98) C version of the following:        */
    /*  ALGORITHM AS 52  APPL. STATIST. (1972) VOL.21, P.226     */
    /*  Returned values were checked with Mathematica 3.01       */

    if (n < 1) {
        printf("\vVector length must be > 0 in avg_var().  Exiting\n");
        exit(1);
    } else {
        *mean = (double) x[0];
        *var = 0.0;
    }

    for (i = 1; i < n; i++) {
        an = (double) (i + 1);
        an1 = (double) (i);
        dx = (x[i] - *mean) / an;
        *var += an * an1 * dx * dx;
        *mean += dx;
    }

    if (n > 1)
        *var /= an1;

    return;
}

float *gen_freqs(long numfreqs, double lof, double df)
/* This routine generates a float vector of length numfreqs */
/* with values set to lof, lof+df, lof+2df, ...             */
/* It is normally used when generating a list of freqs      */
/* for an x-y plot of spectral data.                        */
{
    long i;
    float *freqs;

    freqs = gen_fvect(numfreqs);
    for (i = 0; i < numfreqs; i++) {
        freqs[i] = lof + i * df;
    }
    return freqs;
}

float *gen_fvect(long length)
{
    float *v;

#ifdef USE_FFTW_MALLOC
    v = (float *) fftwf_malloc((size_t) (sizeof(float) * length));
#else
    v = (float *) alloc_aligned_vector(length, sizeof(float));
#endif
    if (!v) {
        perror("\nError in gen_fvect()");
        printf("\n");
        exit(-1);
    }
    return v;
}

double switch_pfdotdot(double pf, double pfdot, double pfdotdot)
{
    double retval;

    if (pf == 0.0 || pfdotdot == 0.0)
        return 0.0;
    else {
        retval = 2.0 * pfdot * pfdot / (pf * pf * pf) - pfdotdot / (pf * pf);
        if (retval == -0)
            return 0.0;
        else
            return retval;
    }
}

void double2float(double *in, float *out, int numpts)
/* Copy a double vector into a float vector */
{
    int ii;

    for (ii = 0; ii < numpts; ii++)
        out[ii] = (float) in[ii];
}

double smearing_from_bw(double dm, double center_freq, double bandwidth)
/* Return the smearing in seconds caused by dispersion, given  */
/* a Dispersion Measure (dm) in cm-3 pc, the central frequency */
/* and the bandwith of the observation in MHz.                 */
{
    if (center_freq == 0.0)
        return 0.0;
    else
        return dm * bandwidth / (0.0001205 * center_freq * center_freq *
                                 center_freq);
}

void set_posn(prepfoldinfo * in, infodata * idata)
{
    if (strcmp(idata->telescope, "None (Artificial Data Set)") != 0) {
        ra_dec_to_string(in->rastr, idata->ra_h, idata->ra_m, idata->ra_s);
        ra_dec_to_string(in->decstr, idata->dec_d, idata->dec_m, idata->dec_s);
    }
}

void ra_dec_to_string(char *radec, int h_or_d, int m, double s)
/* Return a properly formatted string containing RA or DEC values   */
/*   radec is a string with J2000 RA  in the format 'hh:mm:ss.ssss' */
/*   or a string with J2000 DEC in the format 'dd:mm:ss.ssss'       */
{
    int offset = 0;

    if (h_or_d == 0 && (m < 0 || s < 0.0)) {
        radec[0] = '-';
        offset = 1;
    }
    sprintf(radec + offset, "%.2d:%.2d:%07.4f", h_or_d, abs(m), fabs(s));
}

void vect_free(void *vect)
{
#ifdef USE_FFTW_MALLOC
    fftwf_free(vect);
#else
    free(vect);
#endif
}

fcomplex *gen_cvect(long length)
{
    fcomplex *v;

#ifdef USE_FFTW_MALLOC
    v = (fcomplex *) fftwf_malloc((size_t) (sizeof(fcomplex) * length));
#else
    v = (fcomplex *) alloc_aligned_vector(length, sizeof(fcomplex));
#endif
    if (!v) {
        perror("\nError in gen_cvect()");
        printf("\n");
        exit(-1);
    }
    return v;
}

size_t chkfwrite(void *data, size_t type, size_t number, FILE * stream)
{
    size_t num;

    num = fwrite(data, type, number, stream);
    if (num != number && ferror(stream)) {
        perror("\nError in chkfwrite()");
        printf("\n");
        exit(-1);
    }
    return num;
}

FILE *chkfopen(char *path, const char *mode)
{
    FILE *file;

    if ((file = fopen(path, mode)) == NULL) {
        perror("\nError in chkfopen()");
        printf("   path = '%s'\n", path);
        exit(-1);
    }
    return (file);
}


int *gen_ivect(long length)
{
    int *v;

#ifdef USE_FFTW_MALLOC
    v = (int *) fftwf_malloc((size_t) (sizeof(int) * length));
#else
    v = (int *) alloc_aligned_vector(length, sizeof(int));
#endif
    if (!v) {
        perror("\nError in gen_ivect()");
        printf("\n");
        exit(-1);
    }
    return v;
}




void find_min_max_arr(int npts, float *arr, float *min, float *max)
{
    int i;

    *min = 1.1E38;
    *max = -1.1E38;
    for (i = 0; i < npts; i++) {
        if (arr[i] > *max)
            *max = arr[i];
        if (arr[i] < *min)
            *min = arr[i];
    }
}


/*
#define OUTPUT_DMS 1
*/

#define TEST_EQUAL(a, b) (fabs(a) == 0.0 ? \
(fabs((a)-(b)) <= 2 * DBL_EPSILON ? 1 : 0) : \
(fabs((a)-(b))/fabs((a)) <= 2 * DBL_EPSILON ? 1 : 0))

#define TEST_CLOSE(a, b, c) (fabs(a) == 0.0 ? \
(fabs((a)-(b)) <= (c) ? 1 : 0) : \
(fabs((a)-(b))/fabs((a)) <= (c) ? 1 : 0))

/* This is a hack that allows the raw profile data */
/* to be printed on STDOUT so that they can be     */
/* easily imported into Python....                 */
/* #define PRINT_PROFILES 1 */

/********************************************/
/* The following is taken from ppgplot.c by */
/* Nick Patavalis (npat@ariadne.di.uoa.gr)  */
/********************************************/

void minmax(float *v, int nsz, float *min, float *max)
{
    register float *e;
    register float mn, mx;

    for (mn = mx = *v, e = v + nsz; v < e; v++)
        if (*v > mx)
            mx = *v;
        else if (*v < mn)
            mn = *v;
    *min = mn;
    *max = mx;
}

void dminmax(double *v, int nsz, double *min, double *max)
{
    register double *e;
    register double mn, mx;

    for (mn = mx = *v, e = v + nsz; v < e; v++)
        if (*v > mx)
            mx = *v;
        else if (*v < mn)
            mn = *v;
    *min = mn;
    *max = mx;
}


void scaleprof(double *in, float *out, int n, int scalesep, double gmax)
/* Scales an input vector so that it goes from 0.0 to 1.0 */
{
    int ii;
    double norm, min = 1e100, max = -1e100;

    dminmax(in, n, &min, &max);
    if (scalesep) {
        /* Each plot is normalized independently */
        norm = 1.0 / (max - min);
    } else {
        /* All plots are normalized together */
        norm = 1.0 / fabs(gmax);
    }
    if (TEST_CLOSE(min, max, 1.0e-7)) {
        for (ii = 0; ii < n; ii++)
            out[ii] = 0.0;
    } else {
        for (ii = 0; ii < n; ii++)
            out[ii] = (float) ((in[ii] - min) * norm);
    }
}


void fscaleprof(float *in, float *out, int n, int scalesep, double gmax)
/* Scales an input vector so that it goes from 0.0 to 1.0 */
{
    int ii;
    float norm, min = 1e100, max = -1e100;

    minmax(in, n, &min, &max);
    if (scalesep) {
        /* Each plot is normalized independently */
        norm = 1.0 / (max - min);
    } else {
        /* All plots are normalized together */
        norm = 1.0 / gmax;
    }
    if (TEST_CLOSE(min, max, 1.0e-7)) {
        for (ii = 0; ii < n; ii++)
            out[ii] = 0.0;
    } else {
        for (ii = 0; ii < n; ii++)
            out[ii] = (float) ((in[ii] - min) * norm);
    }
}


void lininterp(float min, float max, int npts, float *v)
{
    int ii;
    float step = (max - min) / (npts - 1);

    for (ii = 0; ii < npts; ii++)
        v[ii] = ii * step + min;
}


static void autocal2d(float *a, int rn, int cn,
                      float *fg, float *bg, int nlevels, float *levels,
                      float *x1, float *x2, float *y1, float *y2, float *tr)
{
    //int i;
    float dx1, dx2, dy1, dy2;

    /* autocalibrate intensity-range. */
    if (*fg == *bg) {
        minmax(a, rn * cn, bg, fg);
        //fprintf(stderr,"Intensity range:\n  fg=%f\n  bg=%f\n",*fg,*bg);
    }

    if ((nlevels >= 2) && (levels))
        lininterp(*bg, *fg, nlevels, levels);

    /* autocalibrate x-y range. */
    if ((*x1 == *x2) || (*y1 == *y2))
        cpgqwin(&dx1, &dx2, &dy1, &dy2);
    if (*x1 == *x2) {
        *x1 = dx1;
        *x2 = dx2;
    }
    if (*y1 == *y2) {
        *y1 = dy1;
        *y2 = dy2;
    }
    //fprintf(stderr,"Xrange: [%f, %f]\nYrange[%f, %f]\n",*x1,*x2,*y1,*y2);

    /* calculate transformation vector. */
    tr[2] = tr[4] = 0.0;
    tr[1] = (*x2 - *x1) / cn;
    tr[0] = *x1 - 0.5 * tr[1];
    tr[5] = (*y2 - *y1) / rn;
    tr[3] = *y1 - 0.5 * tr[5];

    //fprintf(stderr,"Tansformation vector:\n");
    //for (i=0; i<6; fprintf(stderr,"  tr[%d]=%f\n",i,tr[i]),i++);
}

/********************************************/

struct dm_curve_summary {
    double peak_dm, peak_chi, zero_chi;
};

static void write_bestprof(prepfoldinfo * search, foldstats * beststats,
                           float *bestprof, double N, double perr,
                           double pderr, double pdderr, double dofeff, const char *reported_dm,
                           const struct dm_curve_summary *dm_curve)
{
    FILE *outfile;
    char *outfilenm;
    int ii;

    outfilenm = (char *) malloc(strlen(search->pgdev) + 10);
    sprintf(outfilenm, "%.*s.bestprof",
            (int) strlen(search->pgdev) - 7, search->pgdev);
    outfile = chkfopen(outfilenm, "w");

    fprintf(outfile, "# Input file       =  %-s\n", search->filenm);
    fprintf(outfile, "# Candidate        =  %-s\n", search->candnm);
    fprintf(outfile, "# Telescope        =  %-s\n", search->telescope);
    if (TEST_EQUAL(search->tepoch, 0.0) || TEST_EQUAL(search->tepoch, -1))
        // -1.0 is for fake data made with makedata
        fprintf(outfile, "# Epoch_topo       =  N/A\n");
    else
        fprintf(outfile, "# Epoch_topo       =  %-.12f\n", search->tepoch);
    if (TEST_EQUAL(search->bepoch, 0.0))
        fprintf(outfile, "# Epoch_bary       =  N/A\n");
    else
        fprintf(outfile, "# Epoch_bary (MJD) =  %-.12f\n", search->bepoch);
    fprintf(outfile, "# T_sample         =  %.6g\n", search->dt);
    fprintf(outfile, "# Data Folded      =  %-.0f\n", N);
    fprintf(outfile, "# Data Avg         =  %-17.15g\n", beststats->data_avg);
    fprintf(outfile, "# Data StdDev      =  %-17.15g\n", sqrt(beststats->data_var));
    fprintf(outfile, "# Profile Bins     =  %d\n", search->proflen);
    fprintf(outfile, "# Profile Avg      =  %-17.15g\n", beststats->prof_avg);
    fprintf(outfile, "# Profile StdDev   =  %-17.15g\n", sqrt(beststats->prof_var));

    {
        double chip, chi_lnp, chi_sig;
        char out2[80];

        chi_lnp = chi2_logp(beststats->redchi * dofeff, dofeff);
        chip = (chi_lnp < -700) ? 0.0 : exp(chi_lnp);
        chi_sig = equivalent_gaussian_sigma(chi_lnp);
        sprintf(out2, "(~%.1f sigma)", chi_sig);
        fprintf(outfile, "# Reduced chi-sqr  =  %.3f\n", beststats->redchi);
        fprintf(outfile, "# Prob(Noise)      <  %.3g   %s\n", chip, out2);
        if (search->nsub > 1)
            fprintf(outfile, "# Best DM          =  %s\n", reported_dm);
        {
            if (search->tepoch != 0.0) {
                fprintf(outfile, "# P_topo (ms)      =  %-17.15g +/- %-.3g\n",
                        search->topo.p1 * 1000.0, perr * 1000.0);
                fprintf(outfile, "# P'_topo (s/s)    =  %-17.15g +/- %-.3g\n",
                        search->topo.p2, pderr);
                fprintf(outfile, "# P''_topo (s/s^2) =  %-17.15g +/- %-.3g\n",
                        search->topo.p3, pdderr);
            } else {
                fprintf(outfile, "# P_topo (ms)      =  N/A\n");
                fprintf(outfile, "# P'_topo (s/s)    =  N/A\n");
                fprintf(outfile, "# P''_topo (s/s^2) =  N/A\n");
            }
            if (search->bepoch != 0.0) {
                fprintf(outfile, "# P_bary (ms)      =  %-17.15g +/- %-.3g\n",
                        search->bary.p1 * 1000.0, perr * 1000.0);
                fprintf(outfile, "# P'_bary (s/s)    =  %-17.15g +/- %-.3g\n",
                        search->bary.p2, pderr);
                fprintf(outfile, "# P''_bary (s/s^2) =  %-17.15g +/- %-.3g\n",
                        search->bary.p3, pdderr);
            } else {
                fprintf(outfile, "# P_bary (ms)      =  N/A\n");
                fprintf(outfile, "# P'_bary (s/s)    =  N/A\n");
                fprintf(outfile, "# P''_bary (s/s^2) =  N/A\n");
            }
        }
        if (TEST_EQUAL(search->orb.p, 0.0)) {
            fprintf(outfile, "# P_orb (s)        =  N/A\n");
            fprintf(outfile, "# asin(i)/c (s)    =  N/A\n");
            fprintf(outfile, "# eccentricity     =  N/A\n");
            fprintf(outfile, "# w (rad)          =  N/A\n");
            fprintf(outfile, "# T_peri           =  N/A\n");
        } else {
            fprintf(outfile, "# P_orb (s)        =  %-17.15g\n", search->orb.p);
            fprintf(outfile, "# asin(i)/c (s)    =  %-17.15g\n", search->orb.x);
            fprintf(outfile, "# eccentricity     =  %-17.15g\n", search->orb.e);
            fprintf(outfile, "# w (deg)          =  %-17.15g\n", search->orb.w);
            fprintf(outfile, "# T_peri           =  %-.12f\n", search->orb.t);
        }
    }
    if (dm_curve) {
        fprintf(outfile, "# DM Curve Peak    =  %.12g\n", dm_curve->peak_dm);
        fprintf(outfile, "# DM Peak RedChi   =  %.9g\n", dm_curve->peak_chi);
        fprintf(outfile, "# Zero DM RedChi   =  %.9g\n", dm_curve->zero_chi);
    }
    fprintf(outfile, "######################################################\n");
    for (ii = 0; ii < search->proflen; ii++)
        fprintf(outfile, "%4d  %.7g\n", ii, bestprof[ii]);
    fclose(outfile);
    free(outfilenm);
}


void CSS_profs(double *inprofs, double *outprofs,
               foldstats * instats, int numprofs, int proflen,
               double *delays, double *sumprof, foldstats * sumstats,
               float *timechi, float chifact)
/* Combine, Scale and Shift 'numprofs' profiles, of length 'proflen',   */
/* into a single profile of length 'proflen'.  The profiles are         */
/* summed after the appropriate 'delays' are added to each profile.     */
{
    int ii, jj, index = proflen, offset, used = 0;
    double rdof, redchi = 0.0, *local_delays;

    /* Initiate the output statistics */
    initialize_foldstats(sumstats);
    sumstats->numprof = proflen;
    rdof = 1.0 / (proflen - 1.0);
    local_delays = gen_dvect(numprofs);

    /* Match combine_profs: round the wrapped negative delay, then shift left.
       Convert all the delays to positive offsets from   */
    /* the phase=0 profile bin, in units of profile bins */
    for (ii = 0; ii < numprofs; ii++) {
        local_delays[ii] = fmod(-delays[ii], proflen);
        if (local_delays[ii] < 0.0)
            local_delays[ii] += proflen;
    }

    /* Set the output arrays to all zeros */
    for (ii = 0; ii < proflen; ii++)
        sumprof[ii] = 0.0;

    /* Start defining the time vs chi-squared array */
    timechi[0] = 1.0;

    /* Loop over the profiles */
    for (ii = 0; ii < numprofs; ii++) {
        if (instats[ii].numdata <= 0.0) {
            index = ii * proflen;
            for (jj = 0; jj < proflen; jj++)
                outprofs[index + jj] = 0.0;
            timechi[ii + 1] = (float) redchi;
            continue;
        }

        /* Calculate the appropriate offset into the profile array */
        offset = (int) (local_delays[ii] + 0.5);

        /* Shift and copy the profiles */
        index = ii * proflen;
        shift_prof(inprofs + index, proflen, -offset, outprofs + index);

        /* Now add the current profile to the summed profile */
        for (jj = 0; jj < proflen; jj++, index++)
            sumprof[jj] += outprofs[index];

        /* Update the output statistics structure */
        sumstats->numdata += instats[ii].numdata;
        sumstats->data_avg += instats[ii].data_avg;
        sumstats->data_var += instats[ii].data_var;
        sumstats->prof_avg += instats[ii].prof_avg;
        sumstats->prof_var += instats[ii].prof_var;
        used++;

        /* Calculate the current chi-squared */
        if (sumstats->prof_var > 0.0)
            redchi = chisqr(sumprof, proflen, sumstats->prof_avg,
                            sumstats->prof_var) * rdof * chifact;
        else
            redchi = 0.0;
        timechi[ii + 1] = (float) redchi;
    }

    /* Profile information gets added together, but */
    /* data set info gets averaged together.        */
    if (used > 0) {
        sumstats->data_avg /= used;
        sumstats->data_var /= used;
    }
    sumstats->redchi = redchi;
    vect_free(local_delays);
}


/* The saved PFD provides the spin model and subband profiles used for Multi.
   Fit only the diagnostic view, within one Fourier bin of the folded spin. */
static float *fit_short_review(prepfoldinfo *search)
{
    const int nbin = search->proflen;
    const int npart = search->npart;
    const double f0 = search->fold.p1;
    const double *times = search->parttimes;
    const double duration = times[npart] - times[0];
    double *ddprofs = gen_dvect((long)npart * nbin);
    foldstats *ddstats = malloc(npart * sizeof(*ddstats));
    double *delays = gen_dvect(npart);
    double *profile = gen_dvect(nbin);
    foldstats stats;

    const double seed_dm = search->bestdm;
    if (1.0 / f0 < .033) {
        const double edge = search->lofreq + (search->numchan - 1) * search->chan_wid;
        const double low = doppler(fmin(search->lofreq, edge), search->avgvoverc);
        const double high = doppler(fmax(search->lofreq, edge), search->avgvoverc);
        /* Limit the residual sweep across the observing band to half a turn. */
        const double dm_span = .5 / (f0 * (delay_from_dm(1.0, low) - delay_from_dm(1.0, high)));
        memset(delays, 0, npart * sizeof(*delays));
        correct_subbands_for_DM(seed_dm, search, ddprofs, ddstats);
        combine_profs(ddprofs, ddstats, npart, nbin, delays, profile, &stats);
        double best_chi = stats.redchi;
        for (int dm = 0; dm < search->numdms; ++dm) {
            const double trial_dm = search->dms[dm];
            if (fabs(trial_dm - seed_dm) > dm_span || trial_dm == seed_dm)
                continue;
            correct_subbands_for_DM(trial_dm, search, ddprofs, ddstats);
            combine_profs(ddprofs, ddstats, npart, nbin, delays, profile, &stats);
            if (stats.redchi > best_chi) {
                best_chi = stats.redchi;
                search->bestdm = trial_dm;
            }
        }
    }
    correct_subbands_for_DM(search->bestdm, search, ddprofs, ddstats);

    vect_free(search->periods);
    search->numperiods = 2 * nbin + 1;
    search->periods = gen_dvect(search->numperiods);
    float *chi = gen_fvect(search->numperiods);
    double best_chi = -1.0;
    int best = nbin;
    for (int trial = 0; trial < search->numperiods; ++trial) {
        search->periods[trial] = 1.0 / (f0 + (nbin - trial) / (duration * nbin));
        const double df = 1.0 / search->periods[trial] - f0;
        for (int part = 0; part < npart; ++part)
            delays[part] = df * times[part] * nbin;
        combine_profs(ddprofs, ddstats, npart, nbin, delays, profile, &stats);
        chi[trial] = stats.redchi;
        const double tolerance = 128.0 * DBL_EPSILON * fmax(1.0, best_chi);
        if (stats.redchi > best_chi + tolerance ||
            (fabs(stats.redchi - best_chi) <= tolerance && abs(trial - nbin) < abs(best - nbin))) {
            best_chi = stats.redchi;
            best = trial;
        }
    }
    switch_f_and_p(f0, search->fold.p2, search->fold.p3,
                   &search->topo.p1, &search->topo.p2, &search->topo.p3);
    search->topo.p1 = search->periods[best];
    vect_free(profile);
    vect_free(delays);
    free(ddstats);
    vect_free(ddprofs);
    return chi;
}

static float *short_review_halves(prepfoldinfo *search, const double *delays)
{
    const int nbin = search->proflen;
    const int nsub = search->nsub;
    const double *times = search->parttimes;
    const double midpoint = (times[0] + times[search->npart]) * .5;
    /* Early/late time and low/high frequency, with the same phase solution. */
    double *sums = calloc(4 * nbin, sizeof(*sums));
    double variances[4] = {0};
    int *dm_shifts = gen_ivect(nsub);
    subband_bin_shifts(search->bestdm, search, dm_shifts);
    for (int part = 0; part < search->npart; ++part) {
        const int time_half = (times[part] + times[part + 1]) * .5 >= midpoint;
        double shift = fmod(-delays[part], nbin);
        if (shift < 0.0)
            shift += nbin;
        const int time_shift = (int)(shift + .5);
        for (int sub = 0; sub < nsub; ++sub) {
            const size_t row = (size_t)part * nsub + sub;
            const foldstats *stats = &search->stats[row];
            if (stats->numdata <= 0.0)
                continue;
            const int band_half = 2 + (sub >= nsub / 2);
            const double *profile = search->rawfolds + row * nbin;
            int offset = (time_shift + dm_shifts[sub]) % nbin;
            for (int bin = 0; bin < nbin; ++bin) {
                const double value = profile[offset] - stats->prof_avg;
                sums[time_half * nbin + bin] += value;
                sums[band_half * nbin + bin] += value;
                if (++offset == nbin)
                    offset = 0;
            }
            variances[time_half] += stats->prof_var;
            variances[band_half] += stats->prof_var;
        }
    }
    float *traces = gen_fvect(4 * (nbin + 1));
    for (int half = 0; half < 4; ++half) {
        const double scale = variances[half] > 0.0 ? 1.0 / sqrt(variances[half]) : 0.0;
        float *trace = traces + half * (nbin + 1);
        for (int bin = 0; bin < nbin; ++bin)
            trace[bin] = sums[half * nbin + bin] * scale;
        trace[nbin] = trace[0];
    }
    vect_free(dm_shifts);
    free(sums);
    return traces;
}

static void plot_half_profiles(const float *phase, float *profiles, int n,
                               float bottom, float top, const char *label)
{
    float low, high;
    find_min_max_arr(2 * n, profiles, &low, &high);
    cpgsvp(.74, .94, bottom, top);
    cpgswin(0.0, 1.0, fminf(-1.0, low * 1.1f), fmaxf(1.0, high * 1.1f));
    cpgsch(.55);
    cpgbox("BCNST", 0.0, 0, "BCNST", 0.0, 0);
    cpgsci(4);
    cpgline(n, phase, profiles);
    cpgsci(2);
    cpgsls(2);
    cpgline(n, phase, profiles + n);
    cpgsls(1);
    cpgsci(1);
    cpgsch(.7);
    cpgmtxt("T", .65, .5, .5, label);
    cpgmtxt("B", 2.25, .5, .5, "Phase");
}

static void plot_short_review(const prepfoldinfo *search, double seed_period, int bestip,
                              float *periodchi, float *halves)
{
    const int n = search->proflen + 1;
    float *phase = gen_fvect(n);
    for (int bin = 0; bin < n; ++bin)
        phase[bin] = (float)bin / search->proflen;
    cpgscr(4, .05, .26, .65);
    cpgscr(2, .75, .12, .15);
    plot_half_profiles(phase, halves, n, .56, .65, "Early (blue) / late (red)");
    plot_half_profiles(phase, halves + 2 * n, n, .12, .29, "Low (blue) / high (red) band");
    vect_free(phase);

    float *offset = gen_fvect(search->numperiods);
    for (int i = 0; i < search->numperiods; ++i)
        offset[i] = 1e6 * (search->periods[i] - seed_period);
    float low, high;
    find_min_max_arr(search->numperiods, periodchi, &low, &high);
    cpgsvp(.74, .94, .40, .49);
    cpgswin(offset[0], offset[search->numperiods - 1], 0.0, fmaxf(1.0, 1.1f * high));
    cpgsch(.55);
    cpgbox("BCNST", 0.0, 0, "BCNST", 0.0, 0);
    cpgline(search->numperiods, offset, periodchi);
    cpgpt(1, offset + bestip, periodchi + bestip, 17);
    cpgsch(.7);
    cpgmtxt("B", 2.25, .5, .5, "Period offset (\\gms)");
    cpgmtxt("R", 2.35, .5, .5, "Reduced \\gx\\u2\\d");
    vect_free(offset);
}

void prepfold_plot(prepfoldinfo * search, plotflags * flags, int xwin, float *ppdot, int ps_only,
                   int screening_stats)
/* Make the beautiful 1 page prepfold output */
{
    struct dm_curve_summary dm_curve;
    int ii, jj, profindex = 0, loops = 1, ct, bestidm = 0, bestip = 0, bestipd = 0;
    double N = 0.0, T, dofeff;
    double parttime, bestp, bestpd, bestpdd;
    double perr, pderr, pdderr;
    double pfold, pdfold, pddfold = 0.0;
    float *ftmparr1, chifact, dt_per_bin;
    foldstats currentstats, beststats;
    /* Best Fold Plot */
    double *dbestprof = NULL;
    float *bestprof = NULL;
    /* Profiles vs Time */
    float *timeprofs = NULL, *parttimes = NULL;
    double *phase_times = NULL;
    /* RedChi vs Time */
    float *timechi = NULL;
    /* Profiles vs DM */
    float *dmprofs = NULL;
    /* DM vs RedChi */
    float *dmchi = NULL;
    const int search_dm_plot = flags->dm_plot_mode >= DM_PLOT_SEARCH;
    const int relative_dm_plot = flags->dm_plot_mode == DM_PLOT_RELATIVE;
    const int nonnegative_dm_plot = flags->dm_plot_mode != DM_PLOT_DEFAULT;
    const int dm_direction = flags->dm_plot_mode == DM_PLOT_INVERSE_SEARCH ? -1 : 1;
    const char *dm_axis_name = search_dm_plot ? "Search DM" : relative_dm_plot ? "Relative DM" : "DM";
    /* The inverse-aligned PFD has residual zero at the search candidate DM. */
    double plot_dm_offset = search->dm_display_offset;
    if (search_dm_plot || relative_dm_plot)
        plot_dm_offset = dm_direction < 0 ? flags->search_dm : 0.0;
    const double summary_dm_offset = search_dm_plot ? plot_dm_offset : search->dm_display_offset;
    const int reviewing = flags->short_review && !flags->nosearch && search->nsub > 1 &&
                          search->npart >= 3 && search->parttimes_len == search->npart + 1 &&
                          search->fold.p1 * (search->parttimes[search->npart] - search->parttimes[0]) > 1.0;
    float *periodchi = reviewing ? fit_short_review(search) : NULL;
    float *review_halves = NULL;
    char reported_dm[32];
    if (search_dm_plot && !reviewing)
        snprintf(reported_dm, sizeof(reported_dm), "%.12g", flags->search_dm);
    else
        snprintf(reported_dm, sizeof(reported_dm), "%.3f", search->bestdm + search->dm_display_offset);
    const double dm_floor = -plot_dm_offset;
    const int grid_start = dm_direction < 0 ? search->numdms - 1 : 0;
    int first_plot_dm = 0;
    /* Order and clip the diagnostic trials in display coordinates. */
    if (nonnegative_dm_plot && dm_direction * search->dms[grid_start] < dm_floor) {
        while (first_plot_dm + 1 < search->numdms &&
               dm_direction * search->dms[grid_start + (first_plot_dm + 1) * dm_direction] <= dm_floor)
            ++first_plot_dm;
    }
    const int num_plot_dms = search->numdms - first_plot_dm;
    const double *plot_dms = search->dms + grid_start + first_plot_dm * dm_direction;
    double *ordered_dms = NULL;
    if (dm_direction < 0 || (nonnegative_dm_plot && plot_dms[0] < dm_floor)) {
        ordered_dms = gen_dvect(num_plot_dms);
        ordered_dms[0] = dm_direction * fmax(dm_floor, dm_direction * plot_dms[0]);
        for (int dm = 1; dm < num_plot_dms; ++dm)
            ordered_dms[dm] = plot_dms[dm * dm_direction];
        plot_dms = ordered_dms;
    }
    /* P-dot vs RedChi */
    float *pdotchi = NULL;
    /* Period P-dot 2D */
    float *ppdot2d = ppdot;

    if (xwin)
        loops = 2;
    
    if (TEST_EQUAL(search->fold.pow, 1.0)) {     /* Barycentric periods */
        bestp = search->bary.p1;
        bestpd = search->bary.p2;
        bestpdd = search->bary.p3;
    } else {                    /* Topocentric periods */
        bestp = search->topo.p1;
        bestpd = search->topo.p2;
        bestpdd = search->topo.p3;
    }
    // The number of samples that can fit across one profile bin
    dt_per_bin = bestp / search->proflen / search->dt;
    
    // Determine the chi^2 correction factor due to the correlations
    // in the profile bins caused by fold()
    dofeff = (search->proflen - 1.0) * DOF_corr(dt_per_bin);
    chifact = 1.0 / DOF_corr(dt_per_bin);
    if (reviewing)
        for (ii = 0; ii < search->numperiods; ++ii)
            periodchi[ii] *= chifact;
    
    printf("Effective number of DOF = %.2f\n", dofeff);
    if (flags->offpulse_chi2) {
        float offpulse = estimate_offpulse_redchi2(search->rawfolds, search->stats,
                                                   search->npart, search->nsub,
                                                   search->proflen, 50, dofeff);
        printf("Off-pulse Reduced chi^2 correction factor = %.2f\n", offpulse);
    }
    

    

    /* Find the indices for the best periods, p-dots, and DMs */
    for (ii = 0; ii < search->numperiods; ii++)
        if (TEST_EQUAL(search->periods[ii], bestp))
            bestip = ii;
    for (ii = 0; ii < search->numpdots; ii++)
        if (TEST_EQUAL(search->pdots[ii], bestpd))
            bestipd = ii;
    if (search->nsub > 1) {
        for (ii = 0; ii < search->numdms; ii++) {
            if (TEST_EQUAL(search->dms[ii], search->bestdm))
                bestidm = ii;
        }
    } else {
        bestidm = 0;
    }

/* This zaps subbands and or parts in the folds */
#if (0)
    int part, sub, phase;

    for (part = 0; part < search->npart; part++) {
        for (sub = 0; sub < search->nsub; sub++) {
            for (phase = 0; phase < search->proflen; phase++) {
                if (part == 30 || sub > 31)
                    search->rawfolds[part * (search->proflen * search->nsub) +
                                     sub * search->proflen + phase] = 0.0;
            }
        }
    }
#endif

    /* Attempt to make show_pfd work on polyco-folded files */
    if (!reviewing && search->fold.pow == 0.0 && ppdot == NULL &&
        bestip == (search->numperiods - 1) / 2 &&
        bestipd == (search->numperiods - 1) / 2 && 1) {
        printf("Assuming this was folded with polycos...\n");
        search->fold.p1 = 1.0 / search->topo.p1;
    }

    // DEBUG: 打印关键参数
    // printf("DEBUG prepfold_plot:\n");
    // printf("  bestp (topo.p1) = %.15e\n", bestp);
    // printf("  bestpd (topo.p2) = %.15e\n", bestpd);
    // printf("  fold.p1 = %.15e\n", search->fold.p1);
    // printf("  fold.p2 = %.15e\n", search->fold.p2);
    // printf("  fold.p3 = %.15e\n", search->fold.p3);

    switch_f_and_p(search->fold.p1, search->fold.p2, search->fold.p3,
                   &pfold, &pdfold, &pddfold);
    
    // printf("  pfold (from switch) = %.15e\n", pfold);
    // printf("  pdfold (from switch) = %.15e\n", pdfold);

    /* Find out how many total points were folded */
    for (ii = 0; ii < search->npart; ii++)
        N += search->stats[ii * search->nsub].numdata;

    /* Calculate the time per part and the total observation time */
    phase_times = gen_dvect(search->npart + 1);
    parttimes = gen_fvect(search->npart + 1);
    if (search->parttimes != NULL && search->parttimes_len == search->npart + 1) {
        memcpy(phase_times, search->parttimes, (search->npart + 1) * sizeof(double));
        T = phase_times[search->npart] - phase_times[0];
    } else {
        T = N * search->dt;
        parttime = search->stats[0].numdata * search->dt;
        for (ii = 0; ii <= search->npart; ii++)
            phase_times[ii] = ii * parttime;
    }
    /* PGPLOT needs float coordinates; phase corrections retain double precision. */
    for (ii = 0; ii <= search->npart; ii++)
        parttimes[ii] = (float) phase_times[ii];

    {                           /* Generate the data we need for the plots */
        double df, dfd, dfdd = 0.0;
        double *currentprof, *ddprofs = search->rawfolds;
        double *delays, *pd_delays, *pdd_delays;
        foldstats *ddstats = search->stats;

        delays = gen_dvect(search->npart);
        pd_delays = gen_dvect(search->npart);
        pdd_delays = gen_dvect(search->npart);
        currentprof = gen_dvect(search->proflen);
        if (search->nsub > 1) {
            ddprofs = gen_dvect(search->npart * search->proflen);
            ddstats = (foldstats *) malloc(search->npart * sizeof(foldstats));
        }

        /* Calculate the delays for the pdotdot */
        if (bestpdd != 0.0)     /* bestpdd=0.0 only if there was no searching over pdd */
            dfdd = switch_pfdotdot(pfold, pdfold, bestpdd) - search->fold.p3;
        for (ii = 0; ii < search->npart; ii++)
            pdd_delays[ii] = fdotdot2phasedelay(dfdd, phase_times[ii]);

        {                       /* Correct for and fold the best profile */
            double *tmp_profs, gmin = 1e100, gmax = -1e100;

            bestprof = gen_fvect(2 * search->proflen);
            dbestprof = gen_dvect(search->proflen);

            /* De-disperse if needed */
            if (search->nsub > 1)
                correct_subbands_for_DM(search->dms[bestidm], search, ddprofs,
                                        ddstats);

            /* Determine the global min and max in the profiles */
            dminmax(ddprofs, search->npart * search->proflen, &gmin, &gmax);
            // Take care of a possible rare corner case
            if (gmax == 0.0)
                gmax = 1.0;

            /* Compute the errors in fdot, and f to correct */
            df = 1.0 / bestp - search->fold.p1;
            dfd = switch_pfdot(pfold, bestpd) - search->fold.p2;

            // printf("  df = %.15e (should be ~0 if consistent)\n", df);
            // printf("  dfd = %.15e (should be ~0 if consistent)\n", dfd);
            // printf("  switch_pfdot(pfold, bestpd) = %.15e\n", switch_pfdot(pfold, bestpd));

            /* Compute the delays for the best profile */
            for (ii = 0; ii < search->npart; ii++)
                delays[ii] = (pdd_delays[ii] + fdot2phasedelay(dfd, phase_times[ii]) +
                              df * phase_times[ii]) * search->proflen;

            /* Create the best profile */
            timechi = gen_fvect(search->npart + 1);
            tmp_profs = gen_dvect(search->npart * search->proflen);
            CSS_profs(ddprofs, tmp_profs, ddstats, search->npart,
                      search->proflen, delays, dbestprof, &beststats, timechi,
                      chifact);
            if (reviewing)
                review_halves = short_review_halves(search, delays);
            double2float(dbestprof, bestprof, search->proflen);
            double2float(dbestprof, bestprof + search->proflen, search->proflen);

            /* Create the time vs phase plot data */
            timeprofs = gen_fvect(2 * search->proflen * search->npart);
            for (ii = 0; ii < search->npart; ii++) {
                profindex = ii * search->proflen;
                scaleprof(tmp_profs + profindex, timeprofs + 2 * profindex,
                          search->proflen, 0, gmax);
                memcpy(timeprofs + 2 * profindex + search->proflen,
                       timeprofs + 2 * profindex, search->proflen * sizeof(float));
            }
            vect_free(tmp_profs);
        }

        if (!reviewing && ppdot == NULL) {    /* Generate the p-pdot plane */
            int ip, ipd;

            ppdot2d = gen_fvect(search->numperiods * search->numpdots);
            for (ipd = 0; ipd < search->numpdots; ipd++) {      /* Loop over the pds */

                /* Compute the error in fdot, and its delays */
                dfd = switch_pfdot(pfold, search->pdots[ipd]) - search->fold.p2;
                for (ii = 0; ii < search->npart; ii++)
                    pd_delays[ii] =
                        pdd_delays[ii] + fdot2phasedelay(dfd, phase_times[ii]);

                for (ip = 0; ip < search->numperiods; ip++) {   /* Loop over the ps */
                    df = 1.0 / search->periods[ip] - search->fold.p1;

                    /* Compute the phase offsets for each subintegration */
                    for (ii = 0; ii < search->npart; ii++)
                        delays[ii] = (pd_delays[ii] +
                                      df * phase_times[ii]) * search->proflen;

                    /* Combine the profiles usingthe above computed delays */
                    combine_profs(ddprofs, ddstats, search->npart, search->proflen,
                                  delays, currentprof, &currentstats);
                    ppdot2d[ipd * search->numperiods + ip] =
                        currentstats.redchi * chifact;
                }
            }
        }

        if (!reviewing) {       /* Create the p vs chi and pd vs chi plots */

            periodchi = gen_fvect(search->numperiods);
            for (ii = 0; ii < search->numperiods; ii++)
                periodchi[ii] = ppdot2d[bestipd * search->numperiods + ii];
            pdotchi = gen_fvect(search->numpdots);
            for (ii = 0; ii < search->numpdots; ii++)
                pdotchi[ii] = ppdot2d[ii * search->numperiods + bestip];
        }

        if (search->nsub > 1) { /* For data with subbands */

            /* Generate the DM vs chi plot */
            if (nonnegative_dm_plot)
                printf("%s curve: %d trials from %.4f to %.4f\n",
                       dm_axis_name, num_plot_dms, dm_direction * plot_dms[0] + plot_dm_offset,
                       dm_direction * plot_dms[num_plot_dms - 1] + plot_dm_offset);
            dmchi = gen_fvect(num_plot_dms);

            /* Compute the errors in fdotdot, fdot, and f to correct */
            df = 1.0 / bestp - search->fold.p1;
            dfd = switch_pfdot(pfold, bestpd) - search->fold.p2;

            /* Compute the delays for the best profile */
            for (ii = 0; ii < search->npart; ii++)
                delays[ii] = (pdd_delays[ii] + fdot2phasedelay(dfd, phase_times[ii]) +
                              df * phase_times[ii]) * search->proflen;

            plot_dm_curve(search, plot_dms, num_plot_dms,
                          ddprofs, ddstats, delays, currentprof, chifact, dmchi);

            if (screening_stats) {
                const int best_plot_dm = (bestidm - grid_start) * dm_direction - first_plot_dm;
                int peak = best_plot_dm >= 0 ? best_plot_dm : 0;
                const double zero_residual = -dm_direction * summary_dm_offset;
                int zero_trial = -1;
                for (int dm = 0; dm < num_plot_dms; ++dm) {
                    if (dmchi[dm] > dmchi[peak]) peak = dm;
                    if (plot_dms[dm] == zero_residual) zero_trial = dm;
                }
                dm_curve.peak_dm = dm_direction * plot_dms[peak] + summary_dm_offset;
                dm_curve.peak_chi = dmchi[peak];
                if (zero_trial >= 0) {
                    dm_curve.zero_chi = dmchi[zero_trial];
                } else {
                    /* Only undo inter-subband delays. Keep the plot's DM range. */
                    correct_subbands_for_DM(zero_residual, search, ddprofs, ddstats);
                    combine_profs(ddprofs, ddstats, search->npart, search->proflen,
                                  delays, currentprof, &currentstats);
                    dm_curve.zero_chi = currentstats.redchi * chifact;
                }
            }

            {                   /* Generate the Subband vs phase plot */
                double *dmdelays, hif, dopplerhif, hifdelay, rdphase;
                double *tmpprofs, *subbanddelays;
                double freq_low, freq_high;

                dmprofs = gen_fvect(search->nsub * search->proflen);
                tmpprofs = gen_dvect(search->npart * search->proflen);

                /* Compute the DM-delays for each subband */
                rdphase = search->fold.p1 * search->proflen;
                /* Normalize freq range to handle +/- chan_wid */
                freq_low = (search->chan_wid >= 0.0)
                               ? search->lofreq
                               : search->lofreq +
                                     (search->numchan - 1.0) *
                                         search->chan_wid;
                freq_high = (search->chan_wid >= 0.0)
                                ? search->lofreq +
                                      (search->numchan - 1.0) *
                                          search->chan_wid
                                : search->lofreq;
                hif = freq_high;
                dopplerhif = doppler(hif, search->avgvoverc);
                hifdelay = delay_from_dm(search->dms[bestidm], dopplerhif);
                /* POSITIVE channel width, as in correct_subbands_for_DM() */
                subbanddelays =
                    subband_delays(search->numchan, search->nsub,
                                   search->dms[bestidm], freq_low,
                                   fabs(search->chan_wid), search->avgvoverc);
                dmdelays = gen_dvect(search->nsub);
                for (ii = 0; ii < search->nsub; ii++)
                    dmdelays[ii] = -(subbanddelays[ii] - hifdelay) * rdphase;
                vect_free(subbanddelays);

                /* Fold each subband */
                for (ii = 0; ii < search->nsub; ii++) {
                    int kk;

                    /* Create a temporary array filled with just the current subbands profiles */
                    for (jj = 0; jj < search->npart; jj++) {
                        int statindex = jj * search->nsub + ii;
                        double numdata = search->stats[statindex].numdata;
                        double prof_avg = search->stats[statindex].prof_avg;
                        double inv_numdata = (numdata > 0.0) ? (1.0 / numdata) : 0.0;
                        memcpy(tmpprofs + jj * search->proflen,
                               search->rawfolds +
                               search->proflen * (jj * search->nsub + ii),
                               sizeof(double) * search->proflen);
                        /* Plot-only normalization: remove baseline and normalize by numdata
                           to suppress masked/low-weight parts in the subband plot. */
                        for (kk = 0; kk < search->proflen; kk++) {
                            double v = tmpprofs[jj * search->proflen + kk] - prof_avg;
                            tmpprofs[jj * search->proflen + kk] = v * inv_numdata;
                        }
                    }

                    /* Create the profile */
                    /* Note that the stats will be incorrect in the following... */
                    for (kk = 0; kk < search->proflen; kk++)
                        currentprof[kk] = 0.0;
                    for (jj = 0; jj < search->npart; jj++) {
                        double *partprof = tmpprofs + jj * search->proflen;
                        /* Apply the same convention as combine_profs():
                         * positive delays shift to the right, so rotate left
                         * by the negative delay.
                         */
                        drotate(partprof, search->proflen,
                                -(delays[jj] + dmdelays[ii]));
                        for (kk = 0; kk < search->proflen; kk++)
                            currentprof[kk] += partprof[kk];
                    }
                    double2float(currentprof, dmprofs + ii * search->proflen,
                                 search->proflen);
                }
                vect_free(tmpprofs);
                vect_free(dmdelays);
            }
        }

        vect_free(delays);
        vect_free(pd_delays);
        vect_free(pdd_delays);
        vect_free(currentprof);
        if (search->nsub > 1) {
            vect_free(ddprofs);
            free(ddstats);
        }
    }

    /* Calculate the errors in the pulsation quantities */

    if (search->tepoch != 0.0 || (search->tepoch == 0.0 && search->bary.p1 == 0.0))
        fold_errors(dbestprof, search->proflen, search->dt, N,
                    beststats.data_var, search->topo.p1, search->topo.p2,
                    search->topo.p3, &perr, &pderr, &pdderr);
    else
        fold_errors(dbestprof, search->proflen, search->dt, N,
                    beststats.data_var, search->bary.p1, search->bary.p2,
                    search->bary.p3, &perr, &pderr, &pdderr);
    vect_free(dbestprof);

    write_bestprof(search, &beststats, bestprof, N, perr, pderr, pdderr, dofeff, reported_dm,
                   screening_stats && search->nsub > 1 ? &dm_curve : NULL);

    /*
     *  Now plot the results
     */

    for (ct = 0; ct < loops; ct++) {
        float min, max, over;

        /*Set the PGPLOT device to an X-Window */

        if (ct == 1)
            strcpy(search->pgdev, "/XWIN");

        /* PGPLOT truncates PostScript paths at 90 bytes. Draw to a short
           private basename in the destination directory, then publish it. */
        int saved_directory = -1;
        char *plot_path = NULL;
        char temporary_plot[] = ".pisces-plot-XXXXXX";
        if (ct == 0) {
            size_t device_length = strlen(search->pgdev);
            plot_path = strndup(search->pgdev, device_length - 4);
            char *slash = strrchr(plot_path, '/');
            saved_directory = open(".", O_RDONLY | O_DIRECTORY);
            if (saved_directory < 0) { perror("Saving plot directory"); exit(EXIT_FAILURE); }
            if (slash) {
                char *parent = strndup(plot_path, slash - plot_path);
                if (chdir(*parent ? parent : "/") != 0) { perror("Opening plot directory"); exit(EXIT_FAILURE); }
                free(parent);
            }
            int temporary_fd = mkstemp(temporary_plot);
            if (temporary_fd < 0) { perror("Creating plot temporary"); exit(EXIT_FAILURE); }
            close(temporary_fd);
            char device[64];
            snprintf(device, sizeof(device), "%s/CPS", temporary_plot);
            if (cpgopen(device) <= 0) { fprintf(stderr, "Cannot open PGPLOT device\n"); exit(EXIT_FAILURE); }
        } else if (cpgopen(search->pgdev) <= 0) {
            fprintf(stderr, "Cannot open PGPLOT window\n"); exit(EXIT_FAILURE);
        }
        
        cpgpap(10.25, 8.5 / 11.0);
        cpgpage();
        cpgiden();
                            /* else {
                                   cpgpap(10.0, 1.0);
                                   } */
        cpgslw(2);
        cpgsch(0.8);

        /* Time versus phase */

#ifdef PRINT_PROFILES
        {
            float min, max;
            FILE *proffile;
/*       printf("\n\ntemplate = Numeric.asarray(["); */
/*       for (ii = 0; ii < search->proflen; ii++){ */
/* 	if (ii == search->proflen - 1) */
/* 	  printf("%.2f])\n\n", bestprof[ii]); */
/* 	else */
/* 	  printf("%.2f, ", bestprof[ii]); */
/*       } */
            printf("\n\navgs = Numeric.asarray([");
            for (ii = 0; ii < search->npart; ii++) {
                if (ii == search->npart - 1)
                    printf("%.2f])\n\n", search->stats[ii].prof_avg);
                else
                    printf("%.2f, ", search->stats[ii].prof_avg);
            }
            printf("\n\nstdevs = Numeric.asarray([");
            for (ii = 0; ii < search->npart; ii++) {
                if (ii == search->npart - 1)
                    printf("%.2f])\n\n", sqrt(search->stats[ii].prof_var));
                else
                    printf("%.2f, ", sqrt(search->stats[ii].prof_var));
            }
            printf("\n\nmaxvals = Numeric.asarray([");
            for (ii = 0; ii < search->npart; ii++) {
                minmax(timeprofs + ii * 2 * search->proflen,
                       search->proflen, &min, &max);
                if (ii == search->npart - 1)
                    printf("%.2f])\n\n", max);
                else
                    printf("%.2f, ", max);
            }
        }
#endif

        cpgsvp(0.06, 0.27, 0.09, 0.68);
        cpgswin(0.0, 1.999, 0.0, T);
        {
            int mincol, maxcol, numcol, nr, nc;
            float l[2] = { 0.0, 1.0 };
            float r[2] = { 1.0, 0.0 };
            float g[2] = { 1.0, 0.0 };
            float b[2] = { 1.0, 0.0 };
            float fg = 0.0, bg = 0.0, tr[6], *levels;
            float x1 = 0.0, y1 = 0.0, x2 = 1.999, y2 = T;

            nr = search->npart;
            nc = 2 * search->proflen;

            cpgqcol(&mincol, &maxcol);
            mincol += 2;
            cpgscir(mincol, maxcol);
            numcol = maxcol - mincol + 1;
            levels = gen_fvect(numcol);
            cpgctab(l, r, g, b, numcol, 1.0, 0.5);
            autocal2d(timeprofs, nr, nc, &fg, &bg, numcol,
                      levels, &x1, &x2, &y1, &y2, tr);
            cpgimag(timeprofs, nc, nr, 0 + 1, nc, 0 + 1, nr, bg, fg, tr);
            vect_free(levels);
        }
        if (1) {                /* if 0 skip the chi-squared vs time plot */
            cpgbox("BCNST", 0.0, 0, "BNST", 0.0, 0);
            // Rescale window and provide ticks for each subint
            cpgswin(0.0, 1.999, 0.0, search->npart);
            cpgbox("", 0.0, 0, "CTSI", 5.0, 5);
        } else
            cpgbox("BCNST", 0.0, 0, "BNST", 0.0, 0);
        cpgmtxt("B", 2.6, 0.5, 0.5, "Phase");
        cpgmtxt("L", 2.1, 0.5, 0.5, "Time (s)");

        /*  Time versus Reduced chisqr */

        find_min_max_arr(search->npart + 1, timechi, &min, &max);
                /* if 0 skip the chi-squared vs time plot */
                /* if 0 skip the chi-squared vs time plot */
        if (search->nsub > 1)
            cpgsvp(0.27, 0.36, 0.09, 0.68);
        else
            cpgsvp(0.27, 0.39, 0.09, 0.68);
        cpgswin(1.1 * max, 0.0, 0.0, T);
            //         cpgbox("BCNST", 0.0, 0, "BST", 0.0, 0);
        cpgbox("BCNST", 0.0, 0, "B", 0.0, 0);
        cpgmtxt("B", 2.6, 0.5, 0.5, "Reduced \\gx\\u2\\d");
        cpgline(search->npart + 1, timechi, parttimes);
        cpgswin(1.1 * max, 0.0, search->startT - 0.0001, search->endT + 0.0001);
        if (search->nsub > 1)
            cpgsch(0.7);
        cpgbox("", 0.0, 0, "CMST", 0.0, 0);
        cpgmtxt("R", 2.3, 0.5, 0.5, "Fraction of Observation");
        if (search->nsub > 1)
            cpgsch(0.8);
        

        /* Combined best profile */

        {
            float x[2] = { -0.2, 2.0 }, avg[2];
            float errx = -0.1, erry = beststats.prof_avg, errlen;
            float *phasetwo = NULL;

            cpgsvp(0.06, 0.27, 0.68, 0.94);
            cpgswin(0.0, 1.999, 0.0, 1.0);
            cpgbox("BST", 0.0, 0, "", 0.0, 0);
            cpgsvp(0.039, 0.27, 0.68, 0.94);
            find_min_max_arr(2 * search->proflen, bestprof, &min, &max);
            over = 0.1 * (max - min);
            cpgswin(-0.2, 2.0, min - 2.0 * over, max + over);
            
            cpgmtxt("T", 0.0, 0.5, 0.5, "2 Pulses of Best Profile");
            phasetwo = gen_freqs(2 * search->proflen, 0.0, 1.0 / search->proflen);
            cpgline(2 * search->proflen, phasetwo, bestprof);
            vect_free(phasetwo);

           
            cpgsls(4);
            avg[0] = avg[1] = beststats.prof_avg;
            cpgline(2, x, avg);
            cpgsls(1);
            errlen = sqrt(beststats.prof_var);
            cpgerr1(6, errx, erry, errlen, 2);
            cpgpt(1, &errx, &erry, 5);
                // Only do the following for radio data
            if (1) {
                cpgsls(4);
                avg[0] = avg[1] = beststats.prof_avg;
                cpgline(2, x, avg);
                cpgsls(1);
                errlen = sqrt(beststats.prof_var);
                cpgerr1(6, errx, erry, errlen, 2);
                cpgpt(1, &errx, &erry, 5);
                // Only do the following for radio data
                if (search->lofreq > 0.0 && search->chan_wid > 0.0) {
                    float fmid, tdms, tdt, tcbw, ttot = 0.0;
                    // Middle observing freq
                    fmid =
                        search->lofreq + 0.5 * (search->numchan -
                                                1.0) * search->chan_wid;
                    // Dispersion smearing from a single channel
                    tdms = smearing_from_bw(search->bestdm, fmid, search->chan_wid);
                    // Sample time
                    tdt = search->dt;
                    // 1/channel BW (i.e. best possible time res)
                    tcbw = 1.0 / (search->chan_wid * 1e6);
                    // total time resolution
                    ttot = sqrt(tdms * tdms + tdt * tdt + tcbw * tcbw);
                    // The above in units of a fraction of a period
                    if (search->bepoch != 0.0)
                        ttot /= search->bary.p1;
                    else
                        ttot /= search->topo.p1;
                    // Following is 0.5 * ttot since cpgerr1 gives +/- err in plot
                    cpgerr1(5, 1.0, min - over, 0.5 * ttot, 2);
                }
            }
        }

        if (1) {
            if (search->nsub > 1) {

                /* DM vs reduced chisqr */

                cpgsvp(0.44, 0.66, 0.09, 0.22);
                find_min_max_arr(num_plot_dms, dmchi, &min, &max);
#ifdef OUTPUT_DMS
                {
		    printf("dmchi[0] = %.3f\n", dmchi[0]);
		    printf("Plot DM trials = %d\n", num_plot_dms);

                    int dmnum;

                    printf
                        ("\nThe raw data from the DM vs. Reduced chi-sqr plot:\n\n");
                    printf("   DM      Reduced chi-sqr\n");
                    for (dmnum = 0; dmnum < num_plot_dms; dmnum++)
                        printf("  %.3f     %.3f\n", dm_direction * plot_dms[dmnum] + plot_dm_offset,
                               dmchi[dmnum]);
                    printf("\n");
                }
#endif
                {
                    float dmymax = 1.1 * max;
                    if (dmymax <= 0.0 || dmymax != dmymax)
                        dmymax = 1.0;

                    ftmparr1 = gen_fvect(num_plot_dms);
                    for (ii = 0; ii < num_plot_dms; ii++)
                        ftmparr1[ii] = (float) (dm_direction * plot_dms[ii] + plot_dm_offset);
                    float dmxmin = ftmparr1[0], dmxmax = ftmparr1[num_plot_dms - 1];
                    int single_dm_plot = (num_plot_dms == 1);
                    if (dmxmin == dmxmax) {
                        float half_width = single_dm_plot ? fmaxf(0.5f, (float) fabs(0.01 * dmxmin)) : 0.5f;
                        dmxmin -= half_width;
                        dmxmax += half_width;
                        if (nonnegative_dm_plot || (single_dm_plot && !search->signed_dm_trials))
                            dmxmin = fmaxf(0.0f, dmxmin);
                    }

                    cpgswin(dmxmin, dmxmax, 0.0, dmymax);
                    cpgsch(0.7);
                    cpgbox("BCNST", 0.0, 0, "BCNST", 0.0, 0);
                    cpgmtxt("L", 2.0, 0.5, 0.5, "Reduced \\gx\\u2\\d");
                    cpgsch(0.8);
                    char dm_axis_label[40];
                    snprintf(dm_axis_label, sizeof(dm_axis_label), "%s (pc/cm\\u3\\d)", dm_axis_name);
                    cpgmtxt("B", 2.6, 0.5, 0.5, dm_axis_label);
                    if (single_dm_plot)
                        cpgpt(num_plot_dms, ftmparr1, dmchi, 17);
                    else
                        cpgline(num_plot_dms, ftmparr1, dmchi);
                    vect_free(ftmparr1);
                }

                /* Plots for each subband */

                if (0) {
                    int chanpersb;
                    double lofreq, hifreq, losubfreq, hisubfreq;
                    float *tmpprof, dsubf, foffset, fnorm, *phaseone;

                    tmpprof = gen_fvect(search->proflen + 1);
                    chanpersb = search->numchan / search->nsub;
                    dsubf = chanpersb * search->chan_wid;
                    lofreq = search->lofreq + dsubf - search->chan_wid;
                    hifreq =
                        search->lofreq + search->nsub * dsubf - search->chan_wid;
                    losubfreq = doppler(lofreq, search->avgvoverc);
                    hisubfreq = doppler(hifreq, search->avgvoverc);
                    cpgsvp(0.44, 0.66, 0.3, 0.68);
                    cpgswin(0.0 - 0.01, 1.0 + 0.01, 0.001, search->nsub + 0.999);
                    cpgsch(0.7);
                    cpgbox("BCNST", 0.2, 2, "BNST", 0.0, 0);
                    cpgmtxt("L", 2.0, 0.5, 0.5, "Sub-band");
                    cpgswin(0.0 - 0.01, 1.0 + 0.01, losubfreq - dsubf,
                            hisubfreq + dsubf);
                    cpgbox("", 0.2, 2, "CMST", 0.0, 0);
                    cpgmtxt("R", 2.3, 0.5, 0.5, "Frequency (MHz)");
                    cpgsch(0.8);
                    cpgmtxt("B", 2.5, 0.5, 0.5, "Phase");
                    phaseone =
                        gen_freqs(search->proflen + 1, 0.0, 1.0 / search->proflen);
                    for (ii = 0; ii < search->nsub; ii++) {
                        find_min_max_arr(search->proflen,
                                         dmprofs + ii * search->proflen, &min, &max);
                        foffset =
                            doppler(lofreq + (ii - 0.45) * dsubf, search->avgvoverc);
                        if (min == max) {
                            for (jj = 0; jj < search->proflen; jj++)
                                tmpprof[jj] = 0.45 * dsubf + foffset;
                        } else {
                            fnorm = 0.9 * dsubf / (max - min);
                            for (jj = 0; jj < search->proflen; jj++)
                                tmpprof[jj] = (dmprofs[ii * search->proflen + jj] -
                                               min) * fnorm + foffset;
                        }
                        tmpprof[search->proflen] = tmpprof[0];
                        cpgline(search->proflen + 1, phaseone, tmpprof);
                    }
                    vect_free(phaseone);
                    vect_free(tmpprof);
                } else {
                    double lofreq, hifreq, losubfreq, hisubfreq;

                    /* 规范化频率范围：无论 chan_wid 正负，lofreq_low = 最低频，hifreq_high = 最高频 */
                    double freq_low  = (search->chan_wid >= 0.0)
                                        ? search->lofreq
                                        : search->lofreq + (search->numchan - 1.0) * search->chan_wid;
                    double freq_high = (search->chan_wid >= 0.0)
                                        ? search->lofreq + (search->numchan - 1.0) * search->chan_wid
                                        : search->lofreq;

                    lofreq = freq_low;
                    hifreq = freq_high;

                    // // DEBUG: 打印频率计算信息
                    // printf("\n=== DEBUG: Frequency Calculation in foldzz.c (display) ===\n");
                    // printf("search->lofreq = %.6f MHz\n", search->lofreq);
                    // printf("search->chan_wid = %.6f MHz\n", search->chan_wid);
                    // printf("search->numchan = %d\n", search->numchan);
                    // printf("lofreq_low = %.6f MHz, hifreq_high = %.6f MHz\n", lofreq, hifreq);
                    // printf("==========================================================\n\n");

                    losubfreq = doppler(lofreq, search->avgvoverc);
                    hisubfreq = doppler(hifreq, search->avgvoverc);
                    cpgsvp(0.44, 0.66, 0.3, 0.68);
                    cpgswin(0.0, 2.0, 0.0, search->nsub);
                    {
                        int mincol, maxcol, numcol, nr, nc;
                        float min, max, gmax = -1.0e100;
                        float l[2] = { 0.0, 1.0 };
                        float r[2] = { 1.0, 0.0 };
                        float g[2] = { 1.0, 0.0 };
                        float b[2] = { 1.0, 0.0 };
                        float fg = 0.0, bg = 0.0, tr[6], *levels;
                        float x1 = 0.0, y1 = 0.0, x2 = 1.0, y2 = search->nsub;
                        float *subprofs;

                        nr = search->nsub;
                        nc = search->proflen;
                        subprofs = gen_fvect(nr * nc);
                        cpgqcol(&mincol, &maxcol);
                        mincol += 2;
                        cpgscir(mincol, maxcol);
                        numcol = maxcol - mincol + 1;
                        levels = gen_fvect(numcol);
                        cpgctab(l, r, g, b, numcol, 1.0, 0.5);
                        for (ii = 0; ii < search->nsub; ii++) {
                            profindex = ii * search->proflen;
                            find_min_max_arr(search->proflen,
                                             dmprofs + profindex, &min, &max);
                            if (max > gmax)
                                gmax = max;
                        }
                        for (ii = 0; ii < search->nsub; ii++) {
                            profindex = ii * search->proflen;
                            fscaleprof(dmprofs + profindex, subprofs + profindex,
                                       search->proflen,0, gmax);
                        }
                        autocal2d(subprofs, nr, nc, &fg, &bg, numcol,
                                  levels, &x1, &x2, &y1, &y2, tr);
                        cpgimag(subprofs, nc, nr, 0 + 1, nc, 0 + 1, nr, bg, fg, tr);
                        tr[0] += 1.0;
                        cpgimag(subprofs, nc, nr, 0 + 1, nc, 0 + 1, nr, bg, fg, tr);
                        vect_free(subprofs);
                        vect_free(levels);
                    }
                    cpgswin(0.0 - 0.01, 2.0 + 0.01, 0.0, search->nsub);
                    cpgsch(0.7);
                    cpgbox("CST", 0.4, 2, "", 0.0, 0);
                    cpgbox("BNSTI", 0.4, 2, "BNSTI", 0.0, 0);
                    cpgmtxt("L", 2.0, 0.5, 0.5, "Sub-band");
                    cpgswin(0.0 - 0.01, 2.0 + 0.01, losubfreq, hisubfreq);
                    cpgbox("", 0.4, 2, "CMSTI", 0.0, 0);
                    cpgmtxt("R", 2.5, 0.5, 0.5, "Frequency (MHz)");
                    cpgsch(0.8);
                    cpgmtxt("B", 2.5, 0.5, 0.5, "Phase");
                }
            }

            if (reviewing) {
                plot_short_review(search, pfold, bestip, periodchi, review_halves);
            } else {
                int mincol, maxcol, numcol, nr, nc;
                /* "Astro" (BG=Black, FG=White) (Better for X-win) */
                /*       float l[7] = {0.0, 0.167, 0.333, 0.5, 0.667, 0.833, 1.0}; */
                /*       float r[7] = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0}; */
                /*       float g[7] = {0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0}; */
                /*       float b[7] = {0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0}; */
                /* "Anti-Rainbow" (BG=White, FG=Red) (Better for printing) */
                float l[10] = { 0.0, 0.035, 0.045, 0.225,
                    0.4, 0.41, 0.6, 0.775, 0.985, 1.0
                };
                float r[10] = { 1.0, 1.0, 0.947, 0.0, 0.0,
                    0.0, 0.0, 1.0, 1.0, 1.0
                };
                float g[10] = { 1.0, 0.844, 0.8, 0.0, 0.946,
                    1.0, 1.0, 1.0, 0.0, 0.0
                };
                float b[10] = { 1.0, 1.0, 1.0, 1.0, 1.0, 0.95,
                    0.0, 0.0, 0.0, 0.0
                };
                float fg = 0.0, bg = 0.0, tr[6], *levels, errlen;
                float x1l, x1h, y1l, y1h, x2l, x2h, y2l, y2h;
                char pout[100], pdout[100], fout[100], fdout[100];

                if (0) {
                    /* ApJ Grey  White to dark grey... */
                    l[0] = 0.0;
                    l[1] = 1.0;
                    r[0] = 1.0;
                    r[1] = 0.25;
                    g[0] = 1.0;
                    g[1] = 0.25;
                    b[0] = 1.0;
                    b[1] = 0.25;
                }

                /* Plot Boundaries */

                /* Period / P-dot */
                x1l = (search->periods[0] - pfold) * 1000.0;
                x1h = (search->periods[search->numperiods - 1] - pfold) * 1000.0;
                y1l = search->pdots[0] - pdfold;
                y1h = search->pdots[search->numpdots - 1] - pdfold;
                /* Frequency / F-dot */
                x2l = 1.0 / search->periods[0] - search->fold.p1;
                x2h =
                    1.0 / search->periods[search->numperiods - 1] - search->fold.p1;
                y2l = switch_pfdot(pfold, search->pdots[0]) - search->fold.p2;
                y2h = switch_pfdot(pfold, search->pdots[search->numperiods - 1]) -
                    search->fold.p2;
                sprintf(pout, "Period - %-.8f (ms)", pfold * 1000.0);
                sprintf(fout, "Freq - %-.6f (Hz)", search->fold.p1);
                if (pdfold < 0.0)
                    sprintf(pdout, "P-dot + %-.5g (s/s)", fabs(pdfold));
                else if (TEST_EQUAL(pdfold, 0.0))
                    sprintf(pdout, "P-dot (s/s)");
                else
                    sprintf(pdout, "P-dot - %-.5g (s/s)", pdfold);
                if (search->fold.p2 < 0.0)
                    sprintf(fdout, "F-dot + %-.5g (Hz/s)", fabs(search->fold.p2));
                else if (TEST_EQUAL(search->fold.p2, 0.0))
                    sprintf(fdout, "F-dot (Hz/s)");
                else
                    sprintf(fdout, "F-dot - %-.5g (Hz/s)", search->fold.p2);

                /* Period vs reduced chisqr */

                cpgsch(0.8);
                ftmparr1 = gen_fvect(search->numperiods);
                for (ii = 0; ii < search->numperiods; ii++)
                    ftmparr1[ii] = (search->periods[ii] - pfold) * 1000.0;
                find_min_max_arr(search->numperiods, periodchi, &min, &max);
                if (search->nsub > 1) {
                    cpgsvp(0.74, 0.94, 0.41, 0.51);
                    cpgswin(x1l, x1h, 0.0, 1.1 * max);
                    cpgline(search->numperiods, ftmparr1, periodchi);
                    cpgsch(0.5);
                    cpgbox("BCNST", 0.0, 0, "BCMST", 0.0, 0);
                    cpgsch(0.7);
                    cpgmtxt("B", 2.2, 0.5, 0.5, pout);
                    cpgmtxt("R", 2.4, 0.5, 0.5, "Reduced \\gx\\u2\\d");
                } else {
                    cpgsvp(0.51, 0.82, 0.49, 0.63);
                    cpgswin(x1l, x1h, 0.001, 1.1 * max);
                    cpgline(search->numperiods, ftmparr1, periodchi);
                    cpgsch(0.7);
                    cpgbox("BST", 0.0, 0, "BCMST", 0.0, 0);
                    cpgswin(x2l, x2h, 0.001, 1.1 * max);
                    cpgbox("CMST", 0.0, 0, "", 0.0, 0);
                    cpgsch(0.8);
                    cpgmtxt("T", 1.8, 0.5, 0.5, fout);
                }
                vect_free(ftmparr1);

                /* P-dot vs reduced chisqr */

                ftmparr1 = gen_fvect(search->numpdots);
                for (ii = 0; ii < search->numpdots; ii++)
                    ftmparr1[ii] = search->pdots[ii] - pdfold;
                find_min_max_arr(search->numpdots, pdotchi, &min, &max);
                if (search->nsub > 1) {
                    cpgsvp(0.74, 0.94, 0.58, 0.68);
                    cpgswin(y1l, y1h, 0.0, 1.1 * max);
                    cpgline(search->numpdots, ftmparr1, pdotchi);
                    cpgsch(0.5);
                    cpgbox("BCNST", 0.0, 0, "BCMST", 0.0, 0);
                    cpgsch(0.7);
                    cpgmtxt("B", 2.2, 0.5, 0.5, pdout);
                    cpgmtxt("R", 2.4, 0.5, 0.5, "Reduced \\gx\\u2\\d");
                } else {
                    cpgsvp(0.82, 0.93, 0.09, 0.49);
                    cpgswin(0.001, 1.1 * max, y1l, y1h);
                    cpgline(search->numpdots, pdotchi, ftmparr1);
                    cpgsch(0.7);
                    cpgbox("BCMST", 0.0, 0, "BST", 0.0, 0);
                    cpgswin(0.001, 1.1 * max, y2l, y2h);
                    cpgbox("", 0.0, 0, "CMST", 0.0, 0);
                    cpgsch(0.8);
                    cpgmtxt("T", 4.2, 0.5, 0.5, "Reduced");
                    cpgmtxt("T", 2.8, 0.5, 0.5, "\\gx\\u2\\d");
                    cpgmtxt("R", 2.4, 0.5, 0.5, fdout);
                }
                vect_free(ftmparr1);

                /* P P-dot image */

                if (search->nsub > 1)
                    cpgsvp(0.74, 0.94, 0.09, 0.29);
                else
                    cpgsvp(0.51, 0.82, 0.09, 0.49);
                cpgswin(x1l, x1h, y1l, y1h);
                nr = search->numpdots;
                nc = search->numperiods;
                cpgqcol(&mincol, &maxcol);
                mincol += 2;
                cpgscir(mincol, maxcol);
                numcol = maxcol - mincol + 1;
                levels = gen_fvect(numcol);
                cpgctab(l, r, g, b, numcol, 1.0, 0.5);
                autocal2d(ppdot2d, nr, nc, &fg, &bg, numcol,
                          levels, &x1l, &x1h, &y1l, &y1h, tr);
                cpgimag(ppdot2d, nc, nr, 0 + 1, nc, 0 + 1, nr, bg, fg, tr);
                x1l = (float) ((bestp - pfold) * 1000.0);
                y1l = (float) (bestpd - pdfold);
                /* Plot the error bars on the P-Pdot diagram */
                cpgpt(1, &x1l, &y1l, 5);
                errlen = (float) (perr * 1000.0);
                cpgerrb(5, 1, &x1l, &y1l, &errlen, 2);
                errlen = (float) (pderr);
                cpgerrb(6, 1, &x1l, &y1l, &errlen, 2);
                if (search->nsub > 1) {
                    cpgsch(0.5);
                    cpgbox("BNST", 0.0, 0, "BNST", 0.0, 0);
                    cpgsch(0.7);
                    cpgmtxt("B", 2.4, 0.5, 0.5, pout);
                    cpgmtxt("L", 2.0, 0.5, 0.5, pdout);
                    cpgswin(x2l, x2h, y2l, y2h);
                    cpgsch(0.5);
                    cpgbox("CMST", 0.0, 0, "CMST", 0.0, 0);
                    cpgsch(0.7);
                    cpgmtxt("T", 1.8, 0.5, 0.5, fout);
                    cpgmtxt("R", 2.3, 0.5, 0.5, fdout);
                } else {
                    cpgsch(0.7);
                    cpgbox("BCNST", 0.0, 0, "BCNST", 0.0, 0);
                    cpgsch(0.8);
                    cpgmtxt("B", 2.6, 0.5, 0.5, pout);
                    cpgmtxt("L", 2.1, 0.5, 0.5, pdout);
                }
                vect_free(levels);
                cpgsch(0.8);
            }

            {
                char out[200], out2[100];

                /* Add the Data Info area */

                cpgsvp(0.06, 0.94, 0.09, 0.94);
                cpgsch(0.8);
                const char *display_filename = strrchr(search->filenm, '/');
                cpgmtxt("B", 4.0, 0.0, 0.0, display_filename ? display_filename + 1 : search->filenm);
                cpgsch(1.0);
                cpgsvp(0.27, 0.519, 0.68, 0.94);
                cpgswin(-0.1, 1.00, -0.1, 1.1);
                cpgsch(0.7);
                sprintf(out, "Candidate:  %-s", search->candnm);
                cpgtext(0.0, 1.0, out);
                sprintf(out, "Telescope:  %-s", search->telescope);
                cpgtext(0.0, 0.9, out);
                if (TEST_EQUAL(search->tepoch, 0.0)
                    || TEST_EQUAL(search->tepoch, -1))
                    // -1.0 is for fake data made with makedata
                    sprintf(out, "Epoch\\dtopo\\u = N/A");
                else
                    sprintf(out, "Epoch\\dtopo\\u = %-.11f", search->tepoch);
                cpgtext(0.0, 0.8, out);
                if (TEST_EQUAL(search->bepoch, 0.0))
                    sprintf(out, "Epoch\\dbary\\u = N/A");
                else
                    sprintf(out, "Epoch\\dbary\\u = %-.11f", search->bepoch);
                cpgtext(0.0, 0.7, out);
                sprintf(out, "T\\dsample\\u");
                cpgtext(0.0, 0.6, out);
                if (0)
                    sprintf(out, "=  N/A (Events)");
                else
                    sprintf(out, "=  %.5g", search->dt);
                cpgtext(0.45, 0.6, out);
                if (0)
                    sprintf(out, "Events Folded");
                else
                    sprintf(out, "Data Folded");
                cpgtext(0.0, 0.5, out);
                if (0)
                    sprintf(out, "=  %-.0f", beststats.prof_avg * search->proflen);
                else
                    sprintf(out, "=  %-.0f", N);
                cpgtext(0.45, 0.5, out);
                sprintf(out, "Data Avg");
                cpgtext(0.0, 0.4, out);
                sprintf(out, "=  %.4g", beststats.data_avg);
                cpgtext(0.45, 0.4, out);
                sprintf(out, "Data StdDev");
                cpgtext(0.0, 0.3, out);
                sprintf(out, "=  %.4g", sqrt(beststats.data_var));
                cpgtext(0.45, 0.3, out);
                sprintf(out, "Profile Bins");
                cpgtext(0.0, 0.2, out);
                sprintf(out, "=  %d", search->proflen);
                cpgtext(0.45, 0.2, out);
                sprintf(out, "Profile Avg");
                cpgtext(0.0, 0.1, out);
                sprintf(out, "=  %.4g", beststats.prof_avg);
                cpgtext(0.45, 0.1, out);
                sprintf(out, "Profile StdDev");
                cpgtext(0.0, 0.0, out);
                sprintf(out, "=  %.4g", sqrt(beststats.prof_var));
                cpgtext(0.45, 0.0, out);

                {
                    double chip, chi_lnp, chi_sig;

                    chi_lnp = chi2_logp(beststats.redchi * dofeff, dofeff);
                    chip = (chi_lnp < -700) ? 0.0 : exp(chi_lnp);
                    chi_sig = equivalent_gaussian_sigma(chi_lnp);

                    /* Add the Fold Info area */

                    cpgsvp(0.519, 0.94, 0.68, 0.94);
                    cpgswin(-0.05, 1.05, -0.1, 1.1);
                    cpgsch(0.8);
                    cpgmtxt("T", 0.0, 0.5, 0.5, "Search Information");
                    cpgsch(0.7);
                    sprintf(out, "RA\\dJ2000\\u = %s", search->rastr);
                    cpgtext(0.0, 1.0, out);
                    sprintf(out, "DEC\\dJ2000\\u = %s", search->decstr);
                    cpgtext(0.6, 1.0, out);
                    if (reviewing)
                        cpgtext(0.0, 0.9, "        Review Fit (P-dot fixed)");
                    else if (flags->nosearch)
                        cpgtext(0.0, 0.9, "        Folding Parameters");
                    else
                        cpgtext(0.0, 0.9, "        Best Fit Parameters");
                    sprintf(out2, "(%.1f\\gs)", chi_sig);
                    if (chip == 0.0)
                        sprintf(out,
                                "DOF\\deff\\u = %.2f  \\gx\\u2\\d\\dred\\u = %.3f  P(Noise) ~ 0   %s",
                                dofeff, beststats.redchi, out2);
                    else
                        sprintf(out,
                                "DOF\\deff\\u = %.2f  \\gx\\u2\\d\\dred\\u = %.3f  P(Noise) < %.3g  %s",
                                dofeff, beststats.redchi, chip, out2);
                    cpgtext(0.0, 0.8, out);
                    if (search->nsub > 1) {
                        if (search_dm_plot && reviewing)
                            sprintf(out, "Search DM = %.4f   Review DM = %s", flags->search_dm, reported_dm);
                        else if (search_dm_plot)
                            sprintf(out, "Search DM (pc/cm\\u3\\d) = %s", reported_dm);
                        else if (relative_dm_plot)
                            sprintf(out, "Relative DM (pc/cm\\u3\\d) = %.3f", search->bestdm);
                        else
                            sprintf(out, "Dispersion Measure (DM; pc/cm\\u3\\d) = %s", reported_dm);
                        cpgtext(0.0, 0.7, out);
                    } else {
                        sprintf(out, "Dispersion Measure (DM) = N/A");
                        cpgtext(0.0, 0.7, out);
                    }
                    {
                        if (search->tepoch != 0.0) {
                            cpgnice_output_2(out2, search->topo.p1 * 1000.0,
                                             perr * 1000.0, 0);
                            sprintf(out, "P\\dtopo\\u (ms) = %s", out2);
                            cpgtext(0.0, 0.6, out);
                            cpgnice_output_2(out2, search->topo.p2, pderr, 0);
                            sprintf(out, "P'\\dtopo\\u (s/s) = %s", out2);
                            cpgtext(0.0, 0.5, out);
                            cpgnice_output_2(out2, search->topo.p3, pdderr, 0);
                            sprintf(out, "P''\\dtopo\\u (s/s\\u2\\d) = %s", out2);
                            cpgtext(0.0, 0.4, out);
                        } else {
                            cpgtext(0.0, 0.6, "P\\dtopo\\u (ms) = N/A");
                            cpgtext(0.0, 0.5, "P'\\dtopo\\u (s/s) = N/A");
                            cpgtext(0.0, 0.4, "P''\\dtopo\\u (s/s\\u2\\d) = N/A");
                        }
                        if (search->bepoch != 0.0) {
                            cpgnice_output_2(out2, search->bary.p1 * 1000.0,
                                             perr * 1000.0, 0);
                            sprintf(out, "P\\dbary\\u (ms) = %s", out2);
                            cpgtext(0.6, 0.6, out);
                            cpgnice_output_2(out2, search->bary.p2, pderr, 0);
                            sprintf(out, "P'\\dbary\\u (s/s) = %s", out2);
                            cpgtext(0.6, 0.5, out);
                            cpgnice_output_2(out2, search->bary.p3, pdderr, 0);
                            sprintf(out, "P''\\dbary\\u (s/s\\u2\\d) = %s", out2);
                            cpgtext(0.6, 0.4, out);
                        } else {
                            cpgtext(0.6, 0.6, "P\\dbary\\u (ms) = N/A");
                            cpgtext(0.6, 0.5, "P'\\dbary\\u (s/s) = N/A");
                            cpgtext(0.6, 0.4, "P''\\dbary\\u (s/s\\u2\\d) = N/A");
                        }

                    }
                    cpgtext(0.0, 0.3, "        Binary Parameters");
                    
                    cpgtext(0.0, 0.2, "P\\dorb\\u (s) = N/A");
                    cpgtext(0.0, 0.1, "a\\d1\\usin(i)/c (s) = N/A");
                    cpgtext(0.6, 0.2, "e = N/A");
                    cpgtext(0.6, 0.1, "\\gw (rad) = N/A");
                    cpgtext(0.0, 0.0, "T\\dperi\\u = N/A");
                    
                }
            }
        }
        cpgclos();
        if (ct == 0) {
            char *slash = strrchr(plot_path, '/');
            if (rename(temporary_plot, slash ? slash + 1 : plot_path) != 0) {
                perror("Publishing PostScript plot"); exit(EXIT_FAILURE);
            }
            if (fchdir(saved_directory) != 0) { perror("Restoring plot directory"); exit(EXIT_FAILURE); }
            close(saved_directory);
            if (ps_only) {
                free(plot_path);
                continue;
            }
            size_t length = strlen(search->pgdev);
            char *output_option = malloc(length + 32);
            snprintf(output_option, length + 32, "-sOutputFile=%.*s.png", (int)length - 7, search->pgdev);
            char *arguments[] = {"gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                "-sDEVICE=png16m", "-r200", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                output_option, "-c", "<</Orientation 3>> setpagedevice", "-f", plot_path, NULL};
            pid_t child;
            int error = posix_spawnp(&child, "gs", NULL, NULL, arguments, environ);
            if (error) {
                fprintf(stderr, "Cannot launch Ghostscript: %s\n", strerror(error)); exit(EXIT_FAILURE);
            }
            int status;
            while (waitpid(child, &status, 0) < 0) {
                if (errno != EINTR) { perror("Waiting for Ghostscript"); exit(EXIT_FAILURE); }
            }
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                fprintf(stderr, "Ghostscript failed converting %s (wait status %d)\n", plot_path, status);
                exit(EXIT_FAILURE);
            }
            free(output_option);
            free(plot_path);
        }
    }
    vect_free(bestprof);
    vect_free(timeprofs);
    vect_free(parttimes);
    vect_free(phase_times);
    vect_free(timechi);
    vect_free(periodchi);
    vect_free(review_halves);
    vect_free(pdotchi);
    vect_free(ordered_dms);
    if (ppdot == NULL)
        vect_free(ppdot2d);
    if (search->nsub > 1) {
        vect_free(dmprofs);
        vect_free(dmchi);
    }
}


int ipmpar(int *i)
{
    static int imach[11];
    static int ipmparval;

    imach[1] = 2;
    imach[2] = 31;
    imach[3] = 2147483647;
    imach[4] = 2;
    imach[5] = 24;
    imach[6] = -125;
    imach[7] = 128;
    imach[8] = 53;
    imach[9] = -1021;
    imach[10] = 1024;

    ipmparval = imach[*i];
    return ipmparval;
}


void fftwcall(fcomplex * indata, long nn, int isign)
/* This routine calls the FFTW complex-complex FFT using stored wisdom */
/* files.  It is VERY fast.  nn does _not_ have to be a power of two   */
/* size.  indata is a complex array but stored as floats.              */
{
    fftwf_complex *dataptr = (fftwf_complex *) indata;
    int ii, indata_align, slot, incache = 0, oldestplan = 0;
    //static int goodct = 0, badct = 0;
    static fftwf_plan plancache_forward[4] = { NULL, NULL, NULL, NULL };
    static fftwf_plan plancache_inverse[4] = { NULL, NULL, NULL, NULL };
    static int aligncache[4] = { -99, -99, -99, -99 };
    static int firsttime = 1;
    static int lastslot = 0, lastused[4] = { 0, 0, 0, 0 };
    static long nncache[4] = { 0, 0, 0, 0 };

    // This determines the alignment of the input array.  Allows
    // more flexible calling of FFTW using its plans.
    // A return value of 0 is "properly" aligned.
    indata_align = is_aligned(indata, 16);
    //if (indata_align)
    //    printf("Data not properly aligned (%d)!\n", indata_align);

    // Call the six-step algorithm if the FFT is too big to be
    // efficiently handled by FFTW
    if (nn > BIGFFTWSIZE) {
        tablesixstepfft(indata, nn, isign);
        return;
    }
    // If calling for the first time, read the wisdom file
    if (firsttime)
        read_wisdom();

    // If we used the same plan during the last few calls, use it
    // again.  We keep, in effect, a stack of the 4 most recent plans.
    ii = 0;
    slot = lastslot;
    while (ii < 4) {
        if (nn == nncache[slot] && indata_align == aligncache[slot]) {
            lastused[slot] = 0;
            lastused[(slot + 1) % 4]++;
            lastused[(slot + 2) % 4]++;
            lastused[(slot + 3) % 4]++;
            //printf("Found plan in slot %d (iter = %d):  nn=%ld  align=%d  number=%d\n",
            //       slot, ii, nn, aligncache[slot], goodct++);
            lastslot = slot;
            incache = 1;
            break;
        }
        slot = (slot + 1) % 4;
        ii++;
    }
    if (!incache) {
        if (!firsttime) {
            for (ii = 3; ii >= 0; ii--)
                if (lastused[ii] >= oldestplan)
                    oldestplan = ii;
            // Delete the old plans to prevent memory leaks
            if (plancache_forward[oldestplan])
                fftwf_destroy_plan(plancache_forward[oldestplan]);
            if (plancache_inverse[oldestplan])
                fftwf_destroy_plan(plancache_inverse[oldestplan]);
            plancache_forward[oldestplan] = NULL;
            plancache_inverse[oldestplan] = NULL;
        }
        //printf("Making a new plan for nn=%ld, align=%d (dropping nn=%ld) %d\n",
        //       nn, indata_align, nncache[oldestplan], badct++);
        nncache[oldestplan] = nn;
        aligncache[oldestplan] = indata_align;
        lastused[oldestplan] = 0;
        lastused[(oldestplan + 1) % 4]++;
        lastused[(oldestplan + 2) % 4]++;
        lastused[(oldestplan + 3) % 4]++;
        lastslot = oldestplan;
    }

    const int sign = (isign == FFTW_FORWARD) ? FFTW_FORWARD : FFTW_BACKWARD;
    fftwf_plan *plan = (sign == FFTW_FORWARD) ? &plancache_forward[lastslot]
                                             : &plancache_inverse[lastslot];
    if (!*plan) {
        const unsigned int planflag = (nn > 16384) ? FFTW_ESTIMATE : FFTW_MEASURE;
        // FFTW_MEASURE may overwrite the input while planning.
        fcomplex *datacopy = gen_cvect(nn);
        memcpy(datacopy, dataptr, nn * sizeof(fcomplex));
        *plan = fftwf_plan_dft_1d(nn, dataptr, dataptr, sign, planflag);
        memcpy(dataptr, datacopy, nn * sizeof(fcomplex));
        vect_free(datacopy);
    }
    fftwf_execute_dft(*plan, dataptr, dataptr);
    firsttime = 0;
}

void tablesixstepfft(fcomplex * indata, long nn, int isign)
/*  This is a modified version of a six-step-FFT routine from the    */
/*  apfloat() package.  It is a standard complex FFT.                */
/*  It uses a split-radix, table-look-up, six-step FFT.              */
/*  It is very fast for huge transforms due to high memory locality. */
/*  The forward transform (i.e. normal FFT) is isign=-1              */
{
    long n1, n2, jj, kk, kind;
    double wpr, wpi, wr, wi, theta, tmp1, tmp2;
    int move_size;
    unsigned char *move;
    fftwf_plan plan;
    static fftwf_plan last_plan = NULL;
    static int firsttime = 1, lastn = 0, lastisign = 0;

    /* If calling for the first time, read the wisdom file */
    if (firsttime)
        read_wisdom();

    if (nn < 2)
        return;

    /* Treat the input data as a n1 (rows) x n2 (cols) */
    /* matrix.  Make sure that n2 >= n1.               */

    n1 = good_factor(nn);
    if (n1 == 0) {
        printf("\nLength of FFT in tablesixstepfft() must be factorable\n\n");
        exit(0);
    }
    n2 = nn / n1;

    /* transpose scratch space */

    move_size = (n1 + n2) / 2;
    move = (unsigned char *) malloc(move_size);

    /* first transpose the matrix */

    transpose_fcomplex(indata, n1, n2, move, move_size);

    /* then do n2 transforms of length n1 */

    /* Use FFTW for the small transforms if available. */

    if (n1 == lastn && isign == lastisign) {
        plan = last_plan;
    } else {
        const int N1[1] = { n1 };
        if (firsttime)
            firsttime = 0;
        else
            fftwf_destroy_plan(last_plan);
        plan = fftwf_plan_many_dft(1, N1, n2,
                                   (fftwf_complex *) indata, NULL, 1, n1,
                                   (fftwf_complex *) indata, NULL, 1, n1,
                                   isign, FFTW_ESTIMATE);
        last_plan = plan;
        lastn = n1;
        lastisign = isign;
    }
    fftwf_execute(plan);

    /* transpose the matrix */

    transpose_fcomplex(indata, n2, n1, move, move_size);

    /* then multiply the matrix A_jk by exp(isign * 2 pi i j k / nn) */
    /* Use recursion formulas from NR */

    for (jj = 1; jj < n1; jj++) {
        theta = isign * jj * TWOPI / nn;
        wr = cos(theta);
        wi = sin(theta);
        tmp1 = sin(0.5 * theta);
        wpr = -2.0 * tmp1 * tmp1;
        wpi = wi;
        kind = jj * n2 + 1;
        for (kk = 1; kk < n2; kk++, kind++) {
            tmp1 = indata[kind].r;
            tmp2 = indata[kind].i;
            indata[kind].r = tmp1 * wr - tmp2 * wi;
            indata[kind].i = tmp2 * wr + tmp1 * wi;
            tmp1 = wr;
            wr = tmp1 * wpr - wi * wpi + wr;
            wi = wi * wpr + tmp1 * wpi + wi;
        }
    }

    /* then do n1 transforms of length n2 */

    /* Use FFTW for the small transforms if available. */

    if (n2 == lastn && isign == lastisign) {
        plan = last_plan;
    } else {
        const int N2[1] = { n2 };
        fftwf_destroy_plan(last_plan);
        plan = fftwf_plan_many_dft(1, N2, n1,
                                   (fftwf_complex *) indata, NULL, 1, n2,
                                   (fftwf_complex *) indata, NULL, 1, n2,
                                   isign, FFTW_ESTIMATE);
        last_plan = plan;
        lastn = n2;
        lastisign = isign;
    }
    fftwf_execute(plan);

    // Comment this out so it matches FFTW
    // Scale the FFT if it is an inverse FFT
    //if (isign == 1) {
    //   tmp1 = 1.0 / (double) nn;
    //   for (jj = 0; jj < n1 * n2; jj++) {
    //      indata[jj].r *= tmp1;
    //      indata[jj].i *= tmp1;
    //   }
    //}

    /* last transpose the matrix */

    transpose_fcomplex(indata, n1, n2, move, move_size);
    free(move);
}

void read_wisdom(void)
{
    FILE *wisdomfile;
    static char wisdomfilenm[120];
    char *presto_dir;

    /* First try to import the system wisdom if available */
    fftwf_import_system_wisdom();
    
    /* Try to use $PRESTO/lib directory first, fall back to current directory */
    presto_dir = getenv("PRESTO");
    if (presto_dir != NULL) {
        sprintf(wisdomfilenm, "%s/lib/fftw_wisdom.txt", presto_dir);
    } else {
        sprintf(wisdomfilenm, "./fftw_wisdom.txt");
    }
    
    wisdomfile = fopen(wisdomfilenm, "r");
    if (wisdomfile == NULL) {
        printf("Warning:  Couldn't open '%s'\n"
               "          You should run 'makewisdom'.  See $PRESTO/INSTALL.\n",
               wisdomfilenm);
    } else {
        if (!fftwf_import_wisdom_from_file(wisdomfile))
            printf("Warning:  '%s' is not up-to-date.\n"
                   "          You should run 'makewisdom'.  See $PRESTO/INSTALL.\n",
                   wisdomfilenm);
        fclose(wisdomfile);
    }
    // The following resets errno if one of the wisdom files was not found
    errno = 0;
}

long long good_factor(long long nn)
/* Return the factor of a number that is closest to its sqrt. */
/* If the number is prime, return 0.                          */
{
    long long pp;

    /* Optimal factoring is one factor twice the size of the other */
    /* Try this brute force...                                     */

    pp = (long long) sqrt((double) (nn / 2));
    if (2 * pp * pp == nn)
        return pp;

    /* Calculate the best (closest to each other) factors */
    /* This is certainly not the best way to do this...   */

    pp = (long long) sqrt((double) nn);
    while (pp > 1) {
        if (nn % pp == 0)
            return pp;
        pp--;
    }
    return 0;
}

short transpose_fcomplex(fcomplex * a, int nx, int ny, unsigned char *move,
                         int move_size)
/*
 * TOMS Transpose.  Revised version of algorithm 380.
 * 
 * These routines do in-place transposes of arrays.
 * 
 * [ Cate, E.G. and Twigg, D.W., ACM Transactions on Mathematical Software, 
 *   vol. 3, no. 1, 104-110 (1977) ]
 * 
 * C version by Steven G. Johnson. February 1997.
 *
 * "a" is a 1D array of length ny*nx which contains the nx x ny matrix to be
 * transposed.  "a" is stored in C order (last index varies fastest).  move
 * is a 1D array of length move_size used to store information to speed up
 * the process.  The value move_size=(ny+nx)/2 is recommended.
 * 
 * The return value indicates the success or failure of the routine. Returns 0
 * if okay, -1 if ny or nx < 0, and -2 if move_size < 1. The return value
 * should never be positive, but it it is, it is set to the final position in
 * a when the search is completed but some elements have not been moved.
 * 
 * Note: move[i] will stay zero for fixed points.
 */
{
    int i, j, im, mn;
    fcomplex b, c, d;
    int ncount;
    int k;

    /* check arguments and initialize: */
    if (ny < 0 || nx < 0)
        return -1;
    if (ny < 2 || nx < 2)
        return 0;
    if (move_size < 1)
        return -2;

    if (ny == nx) {
        /*
         * if matrix is square, exchange elements a(i,j) and a(j,i):
         */
        for (i = 0; i < nx; ++i)
            for (j = i + 1; j < nx; ++j) {
                b = a[i + j * nx];
                a[i + j * nx] = a[j + i * nx];
                a[j + i * nx] = b;
            }
        return 0;
    }
    ncount = 2;                 /* always at least 2 fixed points */
    k = (mn = ny * nx) - 1;

    for (i = 0; i < move_size; ++i)
        move[i] = 0;

    if (ny >= 3 && nx >= 3)
        ncount += TOMS_gcd(ny - 1, nx - 1) - 1; /* # fixed points */

    i = 1;
    im = ny;

    while (1) {
        int i1, i2, i1c, i2c;
        int kmi;

    /** Rearrange the elements of a loop
	and its companion loop: **/

        i1 = i;
        kmi = k - i;
        b = a[i1];
        i1c = kmi;
        c = a[i1c];

        while (1) {
            i2 = ny * i1 - k * (i1 / nx);
            i2c = k - i2;
            if (i1 < move_size)
                move[i1] = 1;
            if (i1c < move_size)
                move[i1c] = 1;
            ncount += 2;
            if (i2 == i)
                break;
            if (i2 == kmi) {
                d = b;
                b = c;
                c = d;
                break;
            }
            a[i1] = a[i2];
            a[i1c] = a[i2c];
            i1 = i2;
            i1c = i2c;
        }
        a[i1] = b;
        a[i1c] = c;

        if (ncount >= mn)
            break;              /* we've moved all elements */

    /** Search for loops to rearrange: **/

        while (1) {
            int max;

            max = k - i;
            ++i;
            if (i > max)
                return i;
            im += ny;
            if (im > k)
                im -= k;
            i2 = im;
            if (i == i2)
                continue;
            if (i >= move_size) {
                while (i2 > i && i2 < max) {
                    i1 = i2;
                    i2 = ny * i1 - k * (i1 / nx);
                }
                if (i2 == i)
                    break;
            } else if (!move[i])
                break;
        }
    }

    return 0;
}

static int TOMS_gcd(int a, int b)
/* Return the greatest common denominator of 'a' and 'b' */
{
    int r;
    do {
        r = a % b;
        a = b;
        b = r;
    } while (r != 0);

    return a;
}

int cpgnice_output_2(char *out, double val, double err, int len)
/* Return a string that has the same formatting as       */
/* nice_output_2(), but for PGPLOT.  This way, exponents */
/* are actually in superscript!  Woo-hoo!                */
{
    int inlen, goodlen;
    char tempout[100], part[20], expon[20], *expptr;

    inlen = nice_output_2(tempout, val, err, len);

    /* See if the formatted output */

    expptr = strrchr(tempout, '^');

    /* Not in scientific notation */

    if (expptr == NULL) {
        strcpy(out, tempout);
        return inlen;
    } else {
        goodlen = expptr - tempout;
        strcpy(expon, tempout + goodlen + 1);
        strncpy(part, tempout, goodlen);
        part[goodlen] = 0;
        sprintf(out, "%s\\u%s\\d", part, expon);
        return strlen(out);
    }
}

int bary2topo(double *topotimes, double *barytimes, int numtimes,
              double fb, double fbd, double fbdd,
              double *ft, double *ftd, double *ftdd)
/* Convert a set of barycentric pulsar spin parameters (fb, fbd, fbdd) */
/* into topocentric spin parameters (ft, ftd, ftdd) by performing      */
/* a linear least-squares fit (using GSL's multifit routines).  The    */
/* routine equates the pulse phase using topcentric parameters and     */
/* times to the pulse phase using barycentric parameters and times.    */
{
    double dtmp, chisq;
    int ii, mm = 3, nn, info;
    gsl_matrix *X, *cov;
    gsl_vector *y, *c;
    gsl_multifit_linear_workspace *work;

    if (numtimes < 4) {
        printf("\n'numtimes' < 4 in bary2topo():  Cannot solve.\n\n");
        exit(0);
    }
    nn = numtimes;
    X = gsl_matrix_alloc(nn, mm);
    y = gsl_vector_alloc(nn);
    c = gsl_vector_alloc(mm);
    cov = gsl_matrix_alloc(mm, mm);
    work = gsl_multifit_linear_alloc(nn, mm);
    for (ii = 0; ii < nn; ii++) {
        dtmp = (topotimes[ii] - topotimes[0]) * SECPERDAY;
        gsl_matrix_set(X, ii, 0, dtmp);
        gsl_matrix_set(X, ii, 1, 0.5 * dtmp * dtmp);
        gsl_matrix_set(X, ii, 2, dtmp * dtmp * dtmp / 6.0);
        dtmp = (barytimes[ii] - barytimes[0]) * SECPERDAY;
        gsl_vector_set(y, ii, dtmp * (fb + dtmp * (0.5 * fbd + fbdd * dtmp / 6.0)));
    }
    info = gsl_multifit_linear(X, y, c, cov, &chisq, work);
    *ft = gsl_vector_get(c, 0);
    *ftd = gsl_vector_get(c, 1);
    *ftdd = gsl_vector_get(c, 2);
    gsl_multifit_linear_free(work);
    gsl_matrix_free(X);
    gsl_matrix_free(cov);
    gsl_vector_free(y);
    gsl_vector_free(c);
    return info;
}
