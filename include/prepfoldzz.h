#include <stddef.h>
#include <stdio.h>
#include <cpgplot.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <ctype.h>
#include "cdflib.h"
#include "struchzz.h"
#include <stdlib.h>

#ifndef DBLCORRECT
#define DBLCORRECT    1e-14
#endif

#ifndef EXIT_FAILURE
#define EXIT_FAILURE 1
#endif
#ifndef EXIT_SUCCESS
#define EXIT_SUCCESS 0
#endif

#ifndef _RAWTYPE_PART_DECLARED_
/* Use the following if you want to transform doubles */
/* typedef double rawtype_part; */
typedef float rawtype_part;
#define _RAWTYPE_PART_DECLARED_
#endif			

/* Declare a floating point complex type */
#ifndef _FCOMPLEX_DECLARED_
typedef struct FCOMPLEX {
  rawtype_part r, i;
} fcomplex;
#define _FCOMPLEX_DECLARED_
#endif				/* _FCOMPLEX_DECLARED_ */

#include "fftw3.h"
void fftwcall(fcomplex *indata, long nn, int isign);
void read_wisdom(void);
#ifndef COMPLEXFFT
#define COMPLEXFFT    fftwcall
#endif

#ifndef TWOPI
#define TWOPI         6.2831853071795864769252867665590057683943387987502
#endif

#define BIGFFTWSIZE           200000000

#ifndef POWER
/* Returns unnormalized Fourier power  */
/*   Requires the following variables in calling function */
/*   double powargr, powargi; */
#define POWER(r,i) (powargr=(r),powargi=(i),\
		    powargr*powargr+powargi*powargi)
#endif

#define DBL_EPSILON	__DBL_EPSILON__


#define NEAREST_INT(x) (int) (x < 0 ? ceil(x - 0.5) : floor(x + 0.5))

#define is_aligned(POINTER, BYTE_COUNT) \
    ((uintptr_t)(const void *)(POINTER)) % (BYTE_COUNT)

#ifndef _FCOMPLEX_DECLARED_
typedef struct FCOMPLEX {
    float r, i;
} fcomplex;
#define _FCOMPLEX_DECLARED_
#endif				/* _FCOMPLEX_DECLARED_ */

double *gen_dvect(long length);

void initialize_foldstats(foldstats *stats);

void switch_f_and_p(double in, double ind, double indd,double *out, double *outd, double *outdd);

double phasedelay2fdot(double phasedelay, double time);

double switch_pfdot(double pf, double pfdot);

double phasedelay2fdotdot(double phasedelay, double time);

double dm_from_delay(double delay, double freq_emitted);

void correct_subbands_for_DM(double dm, prepfoldinfo * search, double *ddprofs, foldstats * ddstats);

double doppler(double freq_observed, double voverc);

double delay_from_dm(double dm, double freq_emitted);

double *subband_delays(int numchan, int numsubbands, double dm,double lofreq, double chanwidth, double voverc);

double *dedisp_delays(int numchan, double dm, double lofreq,double chanwidth, double voverc);

void combine_subbands(double *inprofs, foldstats * stats, int numparts, int numsubbands, int proflen, int *delays, double *outprofs, foldstats * outprofstats);

double fdotdot2phasedelay(double fdotdot, double time);

double fdot2phasedelay(double fdot, double time);

void combine_profs(double *profs, foldstats * instats, int numprofs, int proflen, double *delays, double *outprof,foldstats * outstats);

double chisqr(double *data, int numdata, double avg, double var);

void fold_errors(double *prof, int proflen, double dt, double N,double datavar, double p, double pd, double pdd,double *perr, double *pderr, double *pdderr);

double DOF_corr(double dt_per_bin);

int nice_output_2(char *output, double val, double err, int len);

void write_prepfoldinfo(prepfoldinfo * in, char *filename);
void load_plot_pfd(prepfoldinfo * in, char *filename);

void prepfold_plot(prepfoldinfo * search, plotflags * flags, int xwin, float *ppdot, int ps_only,
                   int screening_stats);
/* Make the beautiful 1 page prepfold output */

void delete_prepfoldinfo(prepfoldinfo * in);

void shift_prof(double *prof, int proflen, int shift, double *outprof);

void find_min_max_arr(int npts, float *arr, float *min, float *max);

double chi2_logp(double chi2, double dof);

double log_asymtotic_incomplete_gamma(double a, double z);

double log_asymtotic_gamma(double z);

double equivalent_gaussian_sigma(double logp);

double extended_equiv_gaussian_sigma(double logp);

float estimate_offpulse_redchi2(double *inprofs, foldstats * stats, int numparts, int numsubbands, int proflen, int numtrials, double dofeff);

void avg_var(float *x, int n, double *mean, double *var);

float *gen_freqs(long numfreqs, double lof, double df);

float *gen_fvect(long length);

double switch_pfdotdot(double pf, double pfdot, double pfdotdot);

void double2float(double *in, float *out, int numpts);

double smearing_from_bw(double dm, double center_freq, double bandwidth);

void set_posn(prepfoldinfo * in, infodata * idata);

void ra_dec_to_string(char *radec, int h_or_d, int m, double s);

void vect_free(void *vect);

fcomplex *gen_cvect(long length);

size_t chkfwrite(void *data, size_t type, size_t number, FILE * stream);

FILE *chkfopen(char *path, const char *mode);

int *gen_ivect(long length);


void minmax(float *v, int nsz, float *min, float *max);

void dminmax(double *v, int nsz, double *min, double *max);

void scaleprof(double *in, float *out, int n, int scalesep, double gmax);

void fscaleprof(float *in, float *out, int n, int scalesep, double gmax);

void lininterp(float min, float max, int npts, float *v);

static void autocal2d(float *a, int rn, int cn,float *fg, float *bg, int nlevels, float *levels,float *x1, float *x2, float *y1, float *y2, float *tr);


void CSS_profs(double *inprofs, double *outprofs,foldstats * instats, int numprofs, int proflen,double *delays, double *sumprof, foldstats * sumstats,float *timechi, float chifact);


int ipmpar(int *i);

void fftwcall(fcomplex * indata, long nn, int isign);

void tablesixstepfft(fcomplex * indata, long nn, int isign);

void read_wisdom(void);

long long good_factor(long long nn);

short transpose_fcomplex(fcomplex * a, int nx, int ny, unsigned char *move, int move_size);

static int TOMS_gcd(int a, int b);

int cpgnice_output_2(char *out, double val, double err, int len);

int bary2topo(double *topotimes, double *barytimes, int numtimes, 
	      double fb, double fbd, double fbdd, 
	      double *ft, double *ftd, double *ftdd);
