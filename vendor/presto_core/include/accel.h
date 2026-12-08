#include <glib.h>
#include "presto.h"
#include <accelsearch_cmd.h>

// ACCEL_USELEN must be less than 65536 since we
// use unsigned short ints to index our arrays...
//
// #define ACCEL_USELEN 32000 // This works up to zmax=300 to use 32K FFTs
// #define ACCEL_USELEN 15660 // This works up to zmax=300 to use 16K FFTs
//   The following is probably the best bet for general use given
//   current speeds of FFTs.  However, if you only need to search up
//   to zmax < 100, dropping to 4K FFTs is a few percent faster.  SMR 131110
#define ACCEL_USELEN 7470 // This works up to zmax=300 to use 8K FFTs
// #define ACCEL_USELEN 7960 // This works up to zmax=100 to use 8K FFTs
// #define ACCEL_USELEN 3850 // This works up to zmax=100 to use 4K FFTs
// #define ACCEL_USELEN 1820 // This works up to zmax=100 to use 2K FFTs

/* Stepsize in Fourier Freq */
#define ACCEL_NUMBETWEEN 4
/* Stepsize in Fourier Freq */
#define ACCEL_DR 0.25
/* Reciprocal of ACCEL_DR */
#define ACCEL_RDR 4
/* Stepsize in Fourier F-dot */
#define ACCEL_DZ 2
/* Reciprocal of ACCEL_DZ */
#define ACCEL_RDZ 0.5
/* Stepsize in Fourier F-dot-dot */
#define ACCEL_DW 20
/* Reciprocal of ACCEL_DW */
#define ACCEL_RDW 0.05
/* Closest candidates we will accept as independent */
#define ACCEL_CLOSEST_R 15.0
/* Padding for .dat file reading so that we don't SEGFAULT */
#define ACCEL_PADDING 2000

typedef struct accelobs
{
    long long N;                /* Number of data points in observation */
    long long numbins;          /* Number of spectral bins in the file */
    long long lobin;            /* Lowest spectral bin present in the file */
    long long highestbin;       /* Highest spectral bin present in the file */
    int maxkernlen;             /* Maximum full width (in points, not Fourier bins) of corr kernels */
    int corr_uselen;            /* Number of good data points we will get from high-harm correlations */
    int fftlen;                 /* Length of short FFTs to us in search */
    int numharmstages;          /* Number of stages of harmonic summing */
    int numz;                   /* Number of f-dots searched */
    int numw;                   /* Number of f-dot-dots searched */
    int numbetween;             /* Highest fourier freq resolution (2=interbin) */
    int numzap;                 /* Number of birdies to zap */
    int dat_input;              /* The input file is a short time series */
    int mmap_file;              /* The file number if using MMAP */
    int inmem;                  /* True if we want to keep the full f-fdot plane in RAM */
    int norm_type;              /* 0 = old-style block median, 1 = local-means power norm */
    double dt;                  /* Data sample length (s) */
    double T;                   /* Total observation length */
    double rlo;                 /* Minimum fourier freq to search */
    double rhi;                 /* Maximum fourier freq to search */
    double dr;                  /* Stepsize in fourier freq (1/numbetween) */
    double zlo;                 /* Minimum fourier fdot to search */
    double zhi;                 /* Maximum fourier fdot to search */
    double dz;                  /* Stepsize in fourier fdot */
    double wlo;                 /* Minimum fourier f-dot-dot to search */
    double whi;                 /* Maximum fourier f-dot-dot to search */
    double dw;                  /* Stepsize in fourier f-dot-dot */
    double baryv;               /* Average barycentric velocity during observation */
    float nph;                  /* Freq 0 level if requested, 0 otherwise */
    float sigma;                /* Cutoff sigma to choose a candidate */
    float *powcut;              /* Cutoff powers to choose a cand (per harmsummed) */
    float *ffdotplane;          /* The full f-fdot-fdotdot plane if working in memory */
    double *lobins;             /* The low Fourier freq boundaries to zap (RFI) */
    double *hibins;             /* The high Fourier freq boundaries to zap (RFI) */
    long long *numindep;        /* Number of independent spectra (per harmsummed) */
    FILE *fftfile;              /* The FFT file that we are analyzing */
    FILE *workfile;             /* A text file with candidates as they are found */
    fcomplex *fft;              /* A pointer to the FFT for MMAPing or input time series */
    fcomplex *fft_gpu;          /* Cached FFT copy on the GPU when CUDA helpers need it */
    float *dereddened_fft;      /* Original-length de-reddened FFT for writeback */
    long long dereddened_fft_len; /* Number of original-length de-reddened samples */
    char *rootfilenm;           /* The root filename for associated files. */
    char *candnm;               /* The fourierprop save file for the fundamentals */
    char *accelnm;              /* The filename of the final candidates in text */
    char *workfilenm;           /* The filename of the working candidates in text */
    int use_harmonic_polishing; /* Should we force harmonics to be related */
    int pad;                    /* Zero-padding factor for time series (default 1) */
} accelobs;

typedef struct accelcand
{
    float power;     /* Summed power level (normalized) */
    float sigma;     /* Equivalent sigma based on numindep (above) */
    int numharm;     /* Number of harmonics summed */
    double r;        /* Fourier freq of first harmonic */
    double z;        /* Fourier f-dot of first harmonic */
    double w;        /* Fourier f-dot-dot of first harmonic */
    double *pows;    /* Optimized powers for the harmonics */
    double *hirs;    /* Optimized freqs for the harmonics */
    double *hizs;    /* Optimized f-dots for the harmonics */
    double *hiws;    /* Optimized f-dot-dots for the harmonics */
    rderivs *derivs; /* An rderivs structure for each harmonic */
    unsigned char pooled_arrays; /* Arrays are owned by a batch workspace */
} accelcand;

typedef struct kernel
{
    int z;               /* The fourier f-dot of the kernel */
    int w;               /* The fourier f-dot-dot of the kernel */
    int fftlen;          /* Number of complex points in the kernel */
    int numgoodbins;     /* The number of good points you can get back */
    int numbetween;      /* Fourier freq resolution (2=interbin) */
    int kern_half_width; /* Half width (bins) of the raw kernel. */
    fcomplex *data;      /* The FFTd kernel itself */
} kernel;

typedef struct subharminfo
{
    int numharm;           /* The number of sub-harmonics */
    int harmnum;           /* The sub-harmonic number (fundamental = numharm) */
    int zmax;              /* The maximum Fourier f-dot for this harmonic */
    int wmax;              /* The maximum Fourier f-dot-dot for this harmonic */
    int zlo;               /* Lowest Fourier f-dot covered by these kernels */
    int wlo;               /* Lowest Fourier f-dot-dot covered by these kernels */
    int fundamental_zlo;   /* Lowest fundamental Fourier f-dot for zinds */
    int fundamental_numzs; /* Number of fundamental z planes for zinds */
    int numkern_zdim;      /* Number of kernels calculated in the z dimension */
    int numkern_wdim;      /* Number of kernels calculated in the w dimension */
    int numkern;           /* Total number of kernels in the vector */
    kernel **kern;         /* A 2D array of the kernels themselves, with dimensions of z and w */
    unsigned short *rinds; /* Table of lookup indices for Fourier Freqs: subharmonic r values corresponding to "fundamental" r values */
    unsigned short *zinds; /* Table of lookup indices for Fourier F-dots */
} subharminfo;

typedef struct ffdotpows
{
    long long rlo;         /* Lowest Fourier freq present */
    int zlo;               /* Lowest Fourier f-dot present */
    int wlo;               /* Lowest Fourier f-dot-dot present */
    int numrs;             /* Number of Fourier freqs present */
    int numzs;             /* Number of Fourier f-dots present */
    int numws;             /* Number of Fourier f-dot-dots present */
    float ***powers;       /* 3D Matrix of the powers */
    unsigned short *rinds; /* Table of lookup indices for Fourier Freqs */
    unsigned short *zinds; /* Table of lookup indices for Fourier f-dots */
} ffdotpows;

#define matrix_3d_index(x, y, z, y_len, z_len) ((x * y_len + y) * z_len + z)

typedef struct ffdotpows_cu
{
    long long rlo;         /* Lowest Fourier freq present */
    int zlo;               /* Lowest Fourier f-dot present */
    int wlo;               /* Lowest Fourier f-dot-dot present */
    int numrs;             /* Number of Fourier freqs present */
    int numzs;             /* Number of Fourier f-dots present */
    int numws;             /* Number of Fourier f-dot-dots present */
    float *powers;         /* 3D Matrix of the powers */
    unsigned short *rinds; /* Table of lookup indices for Fourier Freqs */
    unsigned short *zinds; /* Table of lookup indices for Fourier f-dots */
} ffdotpows_cu;

typedef struct AccelFftGroupTask
{
    int fftlen;
    int binoffset;
    int batch_size;
    int ws_len;
    int zs_len;
    int plane_stride;
    int max_rs_len;
    long long fft_base;
    long long output_base;
    fcomplex *pdata;
    fcomplex *fkern;
    float *powers;
} AccelFftGroupTask;

typedef struct SearchValue
{
    long long index;
    float pow;
    float sig;
} SearchValue;

typedef struct AccelCandBatchWorkspace AccelCandBatchWorkspace;
typedef struct AccelCandExecutor AccelCandExecutor;

typedef struct
{
    double sort_s;
    double harmonic_s;
    double optimize_s;
    double props_s;
    double output_s;
} AccelCpu2Timing;

/* accel_utils.c */

subharminfo **create_subharminfos(accelobs *obs);
void free_subharminfos(accelobs *obs, subharminfo **shis);
void create_accelobs(accelobs *obs, infodata *idata,
                     Cmdline *cmd, int usemmap);
GSList *sort_accelcands(GSList *list);
GSList *eliminate_harmonics(GSList *cands, int *numcands);
void accel_realfft_threadsafe(float data[], long n, int isign);
void write_rednoise_dat_from_fft_path(const char *fftpath);
void optimize_accelcand(accelcand *cand, accelobs *obs);
AccelCandBatchWorkspace *optimize_accelcand_batch(accelcand **cand_array,
                                                  int numcands,
                                                  accelobs *obs,
                                                  int omp_threads);
AccelCandExecutor *create_accelcand_executor(int num_threads);
void destroy_accelcand_executor(AccelCandExecutor *executor);
AccelCandBatchWorkspace *optimize_accelcand_batch_executor(
    accelcand **cand_array, int numcands, accelobs *obs,
    AccelCandExecutor *executor);
void free_accelcand_batch_workspace(AccelCandBatchWorkspace *ws);
accelcand **accelcand_array_from_list(GSList *list, int numcands);
void scale_accel_cands_and_obs_for_padding(accelcand **cand_array, int numcands,
                                           fourierprops *props, accelobs *obs);
void output_fundamentals_from_array(fourierprops *props, accelcand **cand_array,
                                    int numcands, accelobs *obs,
                                    infodata *idata);
void output_harmonics_from_array(accelcand **cand_array, int numcands,
                                 accelobs *obs, infodata *idata);
void output_fundamentals(fourierprops *props, GSList *list,
                         accelobs *obs, infodata *idata);
void output_harmonics(GSList *list, accelobs *obs, infodata *idata);
void free_accelcand(gpointer data, gpointer user_data);
void print_accelcand(gpointer data, gpointer user_data);
fcomplex *get_fourier_amplitudes(long long lobin, int numbins, accelobs *obs);
ffdotpows *subharm_fderivs_vol(int numharm, int harmnum,
                               double fullrlo, double fullrhi,
                               subharminfo *shi, accelobs *obs);

ffdotpows *copy_ffdotpows(ffdotpows *orig);
void fund_to_ffdotplane(ffdotpows *ffd, accelobs *obs);
void inmem_add_ffdotpows(ffdotpows *fundamental, accelobs *obs,
                         int numharm, int harmnum);
void fund_to_ffdotplane_trans(ffdotpows *ffd, accelobs *obs);
void inmem_add_ffdotpows_trans(ffdotpows *fundamental, accelobs *obs,
                               int numharm, int harmnum);
void free_ffdotpows(ffdotpows *ffd);
void add_ffdotpows_ptrs(ffdotpows *fundamental, ffdotpows *subharmonic,
                        int numharm, int harmnum);
void add_ffdotpows(ffdotpows *fundamental, ffdotpows *subharmonic,
                   int numharm, int harmnum);
GSList *search_ffdotpows(ffdotpows *ffdot, int numharm,
                         accelobs *obs, GSList *cands);
void free_accelobs(accelobs *obs);
void free_accelobs_gpu_cache(accelobs *obs);
int compare(const void *a, const void *b);
void accelsearch_CPU1(int argc, char *argv[], subharminfo ***subharminfs_ptr, accelobs *obs_ptr, infodata *idata_ptr, Cmdline **cmd_ptr);
int accelsearch_GPU(accelobs *obs, subharminfo **subharminfs, GSList **cands_ptr, Cmdline *cmd);
int accelsearch_GPU_z0_many(accelobs *obs_list, int file_count,
                            subharminfo **subharminfs,
                            GSList **cands_per_file,
                            int *too_large_per_file, Cmdline *cmd);
void accelsearch_GPU_prepare_persistent(accelobs *obs,
                                        subharminfo **subharminfs);
void accelsearch_GPU_release_persistent(void);
void accelsearch_CPU2(GSList **cands, accelobs *obs, infodata *idata, Cmdline *cmd);
void accelsearch_CPU2_nocleanup(GSList **cands, accelobs *obs, infodata *idata,
                                Cmdline *cmd);
void accelsearch_CPU2_nocleanup_timed(GSList **cands, accelobs *obs,
                                      infodata *idata, Cmdline *cmd,
                                      AccelCandExecutor *executor,
                                      AccelCpu2Timing *timing);
