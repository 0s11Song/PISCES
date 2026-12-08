/*
 * PISCES acceleration search: CUDA convolution, harmonic accumulation and thresholding
 * Copyright (c) 2026 PISCES contributors (PISCES modifications).
 * Based on PRESTO/PrestoZL.
 * Copyright (c) 2024 Zhejiang Lab (inherited implementation).
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <assert.h>
#include <cub/block/block_radix_sort.cuh>
#include <thrust/sort.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

// 解决 CUDA __noinline__ 宏与 GLib 的冲突
// CUDA 定义的 __noinline__ 宏会干扰 GLib 的 g_macro__has_attribute 检查
// 必须在包含任何 GLib 头文件之前完全移除该宏定义
#ifdef __CUDACC__
  // 保存 CUDA 的 __noinline__ 定义
  #pragma push_macro("__noinline__")
  #undef __noinline__
  // 注意：不要重新定义 __noinline__，让 GLib 能正常处理
#endif

#include "accel.h"

#ifdef __CUDACC__
  // 恢复 CUDA 的 __noinline__ 定义
  #pragma pop_macro("__noinline__")
#endif

#include "device_launch_parameters.h"
#include "cufft.h"
#include "cufftXt.h"
#include "cuda_helper.h"
#include "accel_fft_bounds.h"
#include "accel_nvtx.h"
#include <math.h>
#include <limits.h>
#include <string.h>
#include <unistd.h>

#ifndef ACCEL_GROUPED_PRE_ZT
#define ACCEL_GROUPED_PRE_ZT 4
#endif

#ifndef ACCEL_GROUPED_PRE_BT
#define ACCEL_GROUPED_PRE_BT 2
#endif

#ifndef ACCEL_STAGE_GROUPED_MAX_TASKS
#define ACCEL_STAGE_GROUPED_MAX_TASKS 64
#endif

#ifndef CUDART_PI_F
#define CUDART_PI_F 3.141592654f
#endif

#define ACCEL_SUBW_DEVICE_CAPACITY 12832
#define ACCEL_HARMONIC_STAGE_CAPACITY 6

__constant__ int subw_device[ACCEL_SUBW_DEVICE_CAPACITY];
__constant__ float powcuts_device[ACCEL_HARMONIC_STAGE_CAPACITY];
__constant__ int numharms_device[ACCEL_HARMONIC_STAGE_CAPACITY];
__constant__ double numindeps_device[ACCEL_HARMONIC_STAGE_CAPACITY];

// Structures to store multiple subharmonics
typedef struct
{
	int harm_fract;
	int subharmonic_wlo;
	unsigned short *subharmonic_zinds;
	unsigned short *subharmonic_rinds;
	float *subharmonic_powers;
	int subharmonic_numzs;
	int subharmonic_numrs;
} SubharmonicMap;

#define ACCEL_MAX_FUSE_SUBHARM_MAPS 31

#ifndef ACCEL_FFT_ACCUMULATE_TASK_DEFINED
#define ACCEL_FFT_ACCUMULATE_TASK_DEFINED
typedef struct
{
	int fftlen;
	int binoffset;
	int batch_size;
	int ws_len;
	int zs_len;
	int numrs;
	int wlo;
	int harm_slot_index;
	long long fft_base;
	fcomplex *pdata;
	fcomplex *fkern;
	unsigned short *rinds;
	unsigned short *zinds;
} AccelFftAccumulateTask;
#endif

#ifndef ACCEL_FFT_PRE_TILE_DEFINED
#define ACCEL_FFT_PRE_TILE_DEFINED
typedef struct
{
	int task_idx;
	int b;
	int w;
	int ztile;
} AccelFftPreTile;
#endif

typedef struct
{
	int *idx_host;
	int *rs_len_host;
} AccelFftHostLayoutCopies;

static void CUDART_CB free_fft_host_layout_copies(void *user_data)
{
	AccelFftHostLayoutCopies *copies =
		(AccelFftHostLayoutCopies *)user_data;

	if (copies == NULL)
		return;
	if (copies->idx_host != NULL)
		cudaFreeHost(copies->idx_host);
	if (copies->rs_len_host != NULL)
		cudaFreeHost(copies->rs_len_host);
	free(copies);
}

extern "C" extern float ***gen_f3Darr_cu(long nhgts, long nrows, long ncols, cudaStream_t stream);

extern "C" extern void do_fft_batch(int fftlen, int binoffset, ffdotpows_cu *ffdot_array, subharminfo *shi, fcomplex *pdata_array, int *idx_array, fcomplex *full_tmpdat_array, fcomplex *full_tmpout_array, int batch_size, fcomplex *fkern, cudaStream_t stream, int padded_powers, long long plane_stride, int max_rs_len_hint);

extern "C" extern void do_fft_batch_accumulate_to_fundamental(int fftlen, int binoffset, ffdotpows_cu *subharmonic_array, ffdotpows_cu *fundamental_array, fcomplex *pdata_array, fcomplex *full_tmpdat_array, int batch_size, fcomplex *fkern, int harm_slot_index, cudaStream_t stream);

extern "C" extern void fuse_add_search_batch(ffdotpows_cu *fundamentals, SubharmonicMap *subhmap, int stages, int fundamental_num, cudaStream_t stream, SearchValue *search_results, unsigned long long int *search_nums, long long pre_size, int proper_batch_size, int max_searchnum, int *too_large, int kk_start, int kk_count);

extern "C" extern kernel **gen_kernmatrix_cu(int numz, int numw);

extern "C" extern void sort_search_results(SearchValue *search_results, unsigned long long int search_num);

extern "C" extern void search_accumulated_stage(ffdotpows_cu *fundamentals, int stage, int numharmstages, int fundamental_num, cudaStream_t stream, SearchValue *search_results, unsigned long long int *search_nums, long long pre_size, int proper_batch_size, int max_searchnum, int *too_large, int kk_start, int kk_count);

extern "C" extern void init_constant_device(int *subw_host, int subw_size, float *powcuts_host, int *numharms_host, double *numindeps_host, int numharmstages_size);

extern "C" extern void clear_cache();

static int accel_fuse_stage5_enabled(void)
{
	static int initialized = 0;
	static int enabled = 1;

	if (!initialized)
	{
		const char *env = getenv("ACCEL_FUSE_STAGE5_KERNEL");
		enabled = !(env != NULL && env[0] == '0');
		initialized = 1;
	}
	return enabled;
}

void init_constant_device(int *subw_host, int subw_size, float *powcuts_host, int *numharms_host, double *numindeps_host, int numharmstages_size)
{
	CUDA_CHECK(cudaMemcpyToSymbol(subw_device, subw_host, subw_size * sizeof(int), 0, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpyToSymbol(powcuts_device, powcuts_host, numharmstages_size * sizeof(float), 0, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpyToSymbol(numharms_device, numharms_host, numharmstages_size * sizeof(int), 0, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpyToSymbol(numindeps_device, numindeps_host, numharmstages_size * sizeof(double), 0, cudaMemcpyHostToDevice));
}

#define NEAREST_INT(x) (int)(x < 0 ? x - 0.5 : x + 0.5)

#define CUDA_THREAD_BLOCK_NUM 64

#define CHECK_CUFFT_ERRORS(call)                                                         \
	{                                                                                    \
		cufftResult_t err;                                                               \
		if ((err = (call)) != CUFFT_SUCCESS)                                             \
		{                                                                                \
			fprintf(stderr, "cuFFT error %d:%s at %s:%d\n", err, _cudaGetErrorEnum(err), \
					__FILE__, __LINE__);                                                 \
			exit(1);                                                                     \
		}                                                                                \
	}

#define MAX_EMBED_DIMS 3

typedef struct
{
	int rank;
	int n[1];
	int inembed[MAX_EMBED_DIMS];
	int istride;
	int idist;
	int onembed[MAX_EMBED_DIMS];
	int ostride;
	int odist;
	int batch;
	int load_callback;
} CufftParams;

/*
 * Bounded cuFFT Plan Cache:
 * cuFFT plans allocate multi-megabyte (or gigabyte) internal device workspaces.
 * Setting MAX_CACHE_SIZE to an excessive value (e.g. 3000) causes silent VRAM
 * exhaustion. Bounding it to 64 provides 100% hit rate across all harmonic stages
 * while automatically destroying old plans to keep GPU memory footprint predictable.
 */
#define MAX_CACHE_SIZE 64

static const char *_cudaGetErrorEnum(cufftResult error);

typedef struct
{
	CufftParams key;
	cufftHandle value;
	size_t workSize;
	void *callback_rows;
} CufftCacheEntry;

CufftCacheEntry cache[MAX_CACHE_SIZE];
int cacheIndex = 0;
int cacheSize = 0;

static void *g_cufft_shared_workspace = NULL;
static size_t g_cufft_shared_workspace_bytes = 0;

/* Compact power output is disjoint from the in-place cuFFT buffer.
 * The single-DM grouped pass reuses this allocation on its own stream. */
static float *g_compact_powers = nullptr;
static size_t g_compact_power_count = 0;
#ifdef ACCEL_HAVE_CUFFTDX
static void *g_dx_rows = nullptr;
static size_t g_dx_rows_size = 0;
#endif
static bool reserve_compact_powers(size_t count)
{
    if (count <= g_compact_power_count)
        return true;
    if (count > SIZE_MAX / sizeof(float))
        return false;
    if (g_compact_powers)
        CUDA_CHECK(cudaFree(g_compact_powers));
    g_compact_powers = nullptr;
    g_compact_power_count = 0;
    if (cudaMalloc(&g_compact_powers, count * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    g_compact_power_count = count;
    return true;
}

/* Group IDs correspond to the three power-of-two FFT lengths. The gather
 * addresses only a slot whose joint load/store plan actually succeeded. */
struct AccelPowerGroup {
    float *powers;
    long long fft_base;
    int stride;
    bool template_major;
};
struct AccelPowerLayout {
    AccelPowerGroup group[3];
};
static __host__ __device__ inline int power_group_index(int fftlen)
{
    return fftlen == 4096 ? 0 : fftlen == 2048 ? 1 : fftlen == 1024 ? 2 : -1;
}

static void ensure_cufft_shared_workspace(size_t required_bytes)
{
	if (required_bytes <= g_cufft_shared_workspace_bytes)
		return;
	if (g_cufft_shared_workspace != NULL)
	{
		CUDA_CHECK(cudaFree(g_cufft_shared_workspace));
		g_cufft_shared_workspace = NULL;
		g_cufft_shared_workspace_bytes = 0;
	}
	// Round up to 16MB boundary
	size_t alloc_bytes = ((required_bytes + 16777215ULL) / 16777216ULL) * 16777216ULL;
	CUDA_CHECK(cudaMalloc(&g_cufft_shared_workspace, alloc_bytes));
	g_cufft_shared_workspace_bytes = alloc_bytes;
}

bool find_in_cache(const CufftParams *params, cufftHandle *cu_plan, size_t *workSize = NULL, void **rows = NULL)
{
	for (int i = 0; i < cacheSize; ++i)
	{
		if (memcmp(params, &cache[i].key, sizeof(CufftParams)) == 0)
		{
			*cu_plan = cache[i].value;
			if (workSize) *workSize = cache[i].workSize;
			if (rows) *rows = cache[i].callback_rows;
			return true;
		}
	}
	return false;
}

void add_to_cache(const CufftParams *params, cufftHandle cu_plan, size_t workSize = 0, void *rows = NULL)
{
	// If cache is full, destroy the old plan before replacing
	if (cacheSize >= MAX_CACHE_SIZE)
	{
		cufftDestroy(cache[cacheIndex].value);
		if (cache[cacheIndex].callback_rows) CUDA_CHECK(cudaFree(cache[cacheIndex].callback_rows));
	}

	// Replace the entry
	cache[cacheIndex].key = *params;
	cache[cacheIndex].value = cu_plan;
	cache[cacheIndex].workSize = workSize;
	cache[cacheIndex].callback_rows = rows;

	// Update cache index
	cacheIndex = (cacheIndex + 1) % MAX_CACHE_SIZE;
	if (cacheSize < MAX_CACHE_SIZE)
	{
		cacheSize += 1;
	}
}

void clear_cache()
{
	for (int i = 0; i < cacheSize; ++i)
	{
		cufftDestroy(cache[i].value);
		if (cache[i].callback_rows) CUDA_CHECK(cudaFree(cache[i].callback_rows));
	}
	cacheIndex = 0;
	cacheSize = 0;
#ifdef ACCEL_HAVE_CUFFTDX
    if (g_dx_rows) CUDA_CHECK(cudaFree(g_dx_rows));
    g_dx_rows = nullptr;
    g_dx_rows_size = 0;
#endif
    if (g_compact_powers) CUDA_CHECK(cudaFree(g_compact_powers));
    g_compact_powers = nullptr;
    g_compact_power_count = 0;
	if (g_cufft_shared_workspace != NULL)
	{
		cudaFree(g_cufft_shared_workspace);
		g_cufft_shared_workspace = NULL;
		g_cufft_shared_workspace_bytes = 0;
	}
}

static cufftHandle get_or_create_cufft_plan(int fftlen, int batch, cudaStream_t stream)
{
	cufftHandle cu_plan = 0;
	CufftParams params = {};
	params.rank = 1;
	params.n[0] = fftlen;
	params.istride = 1;
	params.ostride = 1;
	params.idist = fftlen;
	params.odist = fftlen;
	params.batch = batch;
	size_t workSize = 0;

	if (!find_in_cache(&params, &cu_plan, &workSize))
	{
		CHECK_CUFFT_ERRORS(cufftCreate(&cu_plan));
		CHECK_CUFFT_ERRORS(cufftSetAutoAllocation(cu_plan, 0));
		cufftResult plan_err = cufftMakePlan1d(cu_plan, fftlen, CUFFT_C2C, batch, &workSize);
		if (plan_err != CUFFT_SUCCESS)
		{
			fprintf(stderr, "cuFFT error %d:%s at %s:%d (fftlen=%d, batch=%d)\n",
					plan_err, _cudaGetErrorEnum(plan_err), __FILE__, __LINE__, fftlen, batch);
			exit(1);
		}
		add_to_cache(&params, cu_plan, workSize);
	}

	if (workSize > 0)
	{
		ensure_cufft_shared_workspace(workSize);
		CHECK_CUFFT_ERRORS(cufftSetWorkArea(cu_plan, g_cufft_shared_workspace));
	}
	CHECK_CUFFT_ERRORS(cufftSetStream(cu_plan, stream));
	return cu_plan;
}

static const char *_cudaGetErrorEnum(cufftResult error)
{
	switch (error)
	{
	case CUFFT_SUCCESS:
		return "CUFFT_SUCCESS";

	case CUFFT_INVALID_PLAN:
		return "CUFFT_INVALID_PLAN";

	case CUFFT_ALLOC_FAILED:
		return "CUFFT_ALLOC_FAILED";

	case CUFFT_INVALID_TYPE:
		return "CUFFT_INVALID_TYPE";

	case CUFFT_INVALID_VALUE:
		return "CUFFT_INVALID_VALUE";

	case CUFFT_INTERNAL_ERROR:
		return "CUFFT_INTERNAL_ERROR";

	case CUFFT_EXEC_FAILED:
		return "CUFFT_EXEC_FAILED";

	case CUFFT_SETUP_FAILED:
		return "CUFFT_SETUP_FAILED";

	case CUFFT_INVALID_SIZE:
		return "CUFFT_INVALID_SIZE";

	case CUFFT_UNALIGNED_DATA:
		return "CUFFT_UNALIGNED_DATA";

#ifdef CUFFT_INVALID_DEVICE
	case CUFFT_INVALID_DEVICE:
		return "CUFFT_INVALID_DEVICE";
#endif

#ifdef CUFFT_NO_WORKSPACE
	case CUFFT_NO_WORKSPACE:
		return "CUFFT_NO_WORKSPACE";
#endif

#ifdef CUFFT_NOT_IMPLEMENTED
	case CUFFT_NOT_IMPLEMENTED:
		return "CUFFT_NOT_IMPLEMENTED";
#endif

#ifdef CUFFT_NOT_SUPPORTED
	case CUFFT_NOT_SUPPORTED:
		return "CUFFT_NOT_SUPPORTED";
#endif

#ifdef CUFFT_MISSING_DEPENDENCY
	case CUFFT_MISSING_DEPENDENCY:
		return "CUFFT_MISSING_DEPENDENCY";
#endif

#ifdef CUFFT_NVRTC_FAILURE
	case CUFFT_NVRTC_FAILURE:
		return "CUFFT_NVRTC_FAILURE";
#endif

#ifdef CUFFT_NVJITLINK_FAILURE
	case CUFFT_NVJITLINK_FAILURE:
		return "CUFFT_NVJITLINK_FAILURE";
#endif

#ifdef CUFFT_NVSHMEM_FAILURE
	case CUFFT_NVSHMEM_FAILURE:
		return "CUFFT_NVSHMEM_FAILURE";
#endif
	}

	return "<unknown>";
}

static int accel_diag_env_enabled_uncached(const char *name)
{
	const char *value = getenv(name);
	if (value == NULL || value[0] == '\0')
		return 0;
	if (strcmp(value, "0") == 0 || strcmp(value, "false") == 0 ||
		strcmp(value, "FALSE") == 0 || strcmp(value, "off") == 0 ||
		strcmp(value, "OFF") == 0)
		return 0;
	return 1;
}

static int accel_diag_cufft_enabled(void)
{
	static int cached = -1;
	if (cached < 0)
		cached = accel_diag_env_enabled_uncached("ACCEL_DIAG_CUFFT");
	return cached;
}

static int accel_diag_memlog_enabled(void)
{
	static int cached = -1;
	if (cached < 0)
		cached = accel_diag_env_enabled_uncached("ACCEL_DIAG_MEMLOG");
	return cached;
}

static int accel_diag_sync_pre_enabled(void)
{
	static int cached = -1;
	if (cached < 0)
		cached = accel_diag_env_enabled_uncached("ACCEL_DIAG_SYNC_PRE");
	return cached;
}

static int accel_diag_group_layout_enabled(void)
{
	static int cached = -1;
	if (cached < 0)
		cached = accel_diag_env_enabled_uncached("ACCEL_DIAG_GROUP_LAYOUT");
	return cached;
}

static void accel_diag_print_runtime_once(void)
{
	static int printed = 0;
	if (printed)
		return;
	printed = 1;

	int device = -1;
	cudaError_t cuda_err = cudaGetDevice(&device);
	int driver_version = 0;
	int runtime_version = 0;
	int cufft_version = 0;
	(void)cudaDriverGetVersion(&driver_version);
	(void)cudaRuntimeGetVersion(&runtime_version);
	(void)cufftGetVersion(&cufft_version);

	if (cuda_err == cudaSuccess)
	{
		cudaDeviceProp props;
		cudaError_t prop_err = cudaGetDeviceProperties(&props, device);
		if (prop_err == cudaSuccess)
		{
			fprintf(stderr,
					"[ACCEL_DIAG_CUFFT] pid=%ld device=%d name=\"%s\" "
					"cc=%d.%d driver=%d runtime=%d cufft=%d "
					"cacheSize=%d cacheIndex=%d cacheMax=%d\n",
					(long)getpid(), device, props.name, props.major,
					props.minor, driver_version, runtime_version,
					cufft_version, cacheSize, cacheIndex, MAX_CACHE_SIZE);
			return;
		}
		fprintf(stderr,
				"[ACCEL_DIAG_CUFFT] pid=%ld device=%d "
				"cudaGetDeviceProperties failed: %s driver=%d runtime=%d "
				"cufft=%d cacheSize=%d cacheIndex=%d cacheMax=%d\n",
				(long)getpid(), device, cudaGetErrorString(prop_err),
				driver_version, runtime_version, cufft_version, cacheSize,
				cacheIndex, MAX_CACHE_SIZE);
		return;
	}

	fprintf(stderr,
			"[ACCEL_DIAG_CUFFT] pid=%ld cudaGetDevice failed: %s "
			"driver=%d runtime=%d cufft=%d cacheSize=%d cacheIndex=%d "
			"cacheMax=%d\n",
			(long)getpid(), cudaGetErrorString(cuda_err), driver_version,
			runtime_version, cufft_version, cacheSize, cacheIndex,
			MAX_CACHE_SIZE);
}

static void accel_diag_print_plan_context(const char *tag,
										  const char *mode,
										  int stage,
										  int group_idx,
										  int group_count,
										  int fftlen,
										  long long total_ffts,
										  long long tmp_base_elems,
										  int tile_count,
										  int cache_hit,
										  fcomplex *tmp_array,
										  cudaStream_t stream)
{
	double data_gib = 0.0;
	if (fftlen > 0 && total_ffts > 0)
	{
		data_gib = (double)fftlen * (double)total_ffts *
				   (double)sizeof(cufftComplex) / 1073741824.0;
	}

	fprintf(stderr,
			"[ACCEL_DIAG_CUFFT] %s mode=%s stage=%d group=%d/%d "
			"fftlen=%d total_ffts=%lld data=%.3f GiB "
			"tmp_base_elems=%lld tile_count=%d cache_hit=%d "
			"cacheSize=%d cacheIndex=%d tmp_array=%p stream=%p\n",
			tag, mode, stage, group_idx, group_count, fftlen, total_ffts,
			data_gib, tmp_base_elems, tile_count, cache_hit, cacheSize,
			cacheIndex, (void *)tmp_array, (void *)stream);
}

static void accel_diag_dump_mem(const char *tag,
								const char *mode,
								int stage,
								int group_idx,
								int group_count,
								int fftlen,
								long long total_ffts)
{
	size_t free_b = 0;
	size_t total_b = 0;
	cudaError_t mem_err = cudaMemGetInfo(&free_b, &total_b);
	size_t work_est = 0;
	cufftResult_t est = CUFFT_INVALID_VALUE;
	if (fftlen > 0 && total_ffts > 0 && total_ffts <= INT_MAX)
		est = cufftEstimate1d(fftlen, CUFFT_C2C, (int)total_ffts,
							  &work_est);

	if (mem_err == cudaSuccess)
	{
		fprintf(stderr,
				"[ACCEL_DIAG_MEM] %s mode=%s stage=%d group=%d/%d "
				"fftlen=%d total_ffts=%lld free=%.3f GiB total=%.3f GiB "
				"used=%.3f GiB work_est=%.3f GiB estimate_status=%d:%s\n",
				tag, mode, stage, group_idx, group_count, fftlen,
				total_ffts, (double)free_b / 1073741824.0,
				(double)total_b / 1073741824.0,
				(double)(total_b - free_b) / 1073741824.0,
				(double)work_est / 1073741824.0, (int)est,
				_cudaGetErrorEnum(est));
		return;
	}

	fprintf(stderr,
			"[ACCEL_DIAG_MEM] %s mode=%s stage=%d group=%d/%d "
			"fftlen=%d total_ffts=%lld cudaMemGetInfo failed: %s "
			"work_est=%.3f GiB estimate_status=%d:%s\n",
			tag, mode, stage, group_idx, group_count, fftlen, total_ffts,
			cudaGetErrorString(mem_err),
			(double)work_est / 1073741824.0, (int)est,
			_cudaGetErrorEnum(est));
}

static long long accel_diag_group_need_elems(int fftlen,
											 long long total_ffts,
											 int *overflow)
{
	if (fftlen < 0 || total_ffts < 0)
	{
		*overflow = 1;
		return 0;
	}
	if (fftlen > 0 && total_ffts > LLONG_MAX / (long long)fftlen)
	{
		*overflow = 1;
		return 0;
	}
	return total_ffts * (long long)fftlen;
}

static void accel_diag_check_group_layout(const char *mode,
										  int stage,
										  int group_count,
										  const int *group_fftlen,
										  const long long *group_tmp_base_elems,
										  const long long *group_total_ffts,
										  const int *group_tile_start,
										  const int *group_tile_count)
{
	if (!accel_diag_group_layout_enabled())
		return;

	accel_diag_print_runtime_once();
	fprintf(stderr,
			"[ACCEL_DIAG_GROUP_LAYOUT] mode=%s stage=%d group_count=%d\n",
			mode, stage, group_count);

	for (int gi = 0; gi < group_count; gi++)
	{
		int overflow = 0;
		long long base = group_tmp_base_elems[gi];
		long long need = accel_diag_group_need_elems(
			group_fftlen[gi], group_total_ffts[gi], &overflow);
		long long end = base + need;
		int invalid = overflow || base < 0 || need < 0 || end < base;

		fprintf(stderr,
				"[ACCEL_DIAG_GROUP_LAYOUT] mode=%s stage=%d group=%d "
				"fftlen=%d total_ffts=%lld base=%lld need=%lld end=%lld "
				"tile_start=%d tile_count=%d invalid=%d\n",
				mode, stage, gi, group_fftlen[gi], group_total_ffts[gi],
				base, need, end, group_tile_start[gi],
				group_tile_count[gi], invalid);

		if (invalid)
		{
			fprintf(stderr,
					"Invalid grouped cuFFT layout metadata: mode=%s "
					"stage=%d group=%d\n",
					mode, stage, gi);
			exit(EXIT_FAILURE);
		}

		for (int gj = gi + 1; gj < group_count; gj++)
		{
			int other_overflow = 0;
			long long other_base = group_tmp_base_elems[gj];
			long long other_need = accel_diag_group_need_elems(
				group_fftlen[gj], group_total_ffts[gj], &other_overflow);
			long long other_end = other_base + other_need;
			if (other_overflow || other_base < 0 || other_end < other_base)
				continue;
			if (base < other_end && other_base < end)
			{
				fprintf(stderr,
						"Grouped cuFFT tmp layout overlaps: mode=%s "
						"stage=%d group=%d [%lld,%lld) group=%d "
						"[%lld,%lld)\n",
						mode, stage, gi, base, end, gj, other_base,
						other_end);
				exit(EXIT_FAILURE);
			}
		}
	}
}

__device__ __forceinline__ static void decode_group_local_fft(
	int local_fft,
	int ws_len,
	int zs_len,
	int *b,
	int *ii,
	int *jj)
{
	int planes_per_batch = ws_len * zs_len;
	int plane;

	*b = local_fft / planes_per_batch;
	plane = local_fft - (*b) * planes_per_batch;
	*jj = plane / ws_len;
	*ii = plane - (*jj) * ws_len;
}

__global__ void extract_fourier_amplitudes_batch_kernel(const fcomplex *fft_data, long long fft_lobin,
														 long long fft_numbins, const long long *lobin_array,
														 int numbins, fcomplex *out, int batch_size)
{
	long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)numbins * batch_size;

	if (tid >= total)
	{
		return;
	}

	int batch_id = (int)(tid / numbins);
	int data_idx = (int)(tid % numbins);
	long long src_idx = (lobin_array[batch_id] - fft_lobin) + data_idx;
	fcomplex value = {0.0f, 0.0f};

	if (src_idx >= 0 && src_idx < fft_numbins)
	{
		value = fft_data[src_idx];
	}

	out[tid] = value;
}

extern "C" void extract_fourier_amplitudes_batch_gpu(const fcomplex *fft_data, long long fft_lobin, long long fft_numbins,
													 const long long *lobin_array, int numbins, fcomplex *out, int batch_size,
													 cudaStream_t stream)
{
	long long total = (long long)numbins * batch_size;
	int threads = 256;
	int blocks = (int)((total + threads - 1) / threads);

	extract_fourier_amplitudes_batch_kernel<<<blocks, threads, 0, stream>>>(
		fft_data, fft_lobin, fft_numbins, lobin_array, numbins, out, batch_size);

	CUDA_CHECK(cudaGetLastError());
}

__global__ void extract_fourier_amplitudes_batch_power_kernel(const fcomplex *fft_data,
															  long long fft_lobin,
															  long long fft_numbins,
															  const long long *lobin_array,
															  int numbins, fcomplex *out,
															  float *powers, int batch_size)
{
	long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)numbins * batch_size;

	if (tid >= total)
	{
		return;
	}

	int batch_id = (int)(tid / numbins);
	int data_idx = (int)(tid % numbins);
	long long src_idx = (lobin_array[batch_id] - fft_lobin) + data_idx;
	fcomplex value = {0.0f, 0.0f};

	if (src_idx >= 0 && src_idx < fft_numbins)
	{
		value = fft_data[src_idx];
	}

	out[tid] = value;
	powers[tid] = value.r * value.r + value.i * value.i;
}

extern "C" void extract_fourier_amplitudes_batch_power_gpu(const fcomplex *fft_data,
														   long long fft_lobin,
														   long long fft_numbins,
														   const long long *lobin_array,
														   int numbins, fcomplex *out,
														   float *powers, int batch_size,
														   cudaStream_t stream)
{
	long long total = (long long)numbins * batch_size;
	int threads = 256;
	int blocks = (int)((total + threads - 1) / threads);

	extract_fourier_amplitudes_batch_power_kernel<<<blocks, threads, 0, stream>>>(
		fft_data, fft_lobin, fft_numbins, lobin_array, numbins, out, powers, batch_size);

	CUDA_CHECK(cudaGetLastError());
}

__global__ void scale_data_by_constant_norm_kernel(fcomplex *data_array, int total, double norm)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= total)
	{
		return;
	}

	data_array[tid].r *= (float)norm;
	data_array[tid].i *= (float)norm;
}

__global__ void compute_power_batch_kernel(const fcomplex *data_array, float *powers, int total)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= total)
	{
		return;
	}

	float real = data_array[tid].r;
	float imag = data_array[tid].i;
	powers[tid] = real * real + imag * imag;
}

__global__ void extract_block_median_norms_kernel(const float *sorted_powers, double *norms, int numdata, int batch_size)
{
	int batch_id = blockIdx.x * blockDim.x + threadIdx.x;
	if (batch_id >= batch_size)
	{
		return;
	}

	const int middle = (numdata - 1) / 2;
	const double log2v = 0.69314718055994530942;
	double med = (double)sorted_powers[batch_id * numdata + middle];
	norms[batch_id] = (med > 0.0) ? (1.0 / sqrt(med / log2v)) : 0.0;
}

__global__ void select_block_median_norms_radix_kernel(const float *powers, double *norms, int numdata, int batch_size)
{
	__shared__ unsigned int hist[256];
	__shared__ unsigned int prefix_bits;
	__shared__ unsigned int prefix_mask;
	__shared__ int target_rank;

	const int batch_id = blockIdx.x;
	if (batch_id >= batch_size)
	{
		return;
	}

	const float *batch_powers = powers + (size_t)batch_id * (size_t)numdata;

	if (threadIdx.x == 0)
	{
		prefix_bits = 0u;
		prefix_mask = 0u;
		target_rank = (numdata - 1) / 2;
	}
	__syncthreads();

	/*
	 * powers are computed as real^2 + imag^2, so they are non-negative finite
	 * floats.  For this domain, IEEE754 bit patterns preserve numeric ordering,
	 * which lets us perform an exact kth-element selection via radix refinement.
	 */
#pragma unroll
	for (int shift = 24; shift >= 0; shift -= 8)
	{
		for (int ii = threadIdx.x; ii < 256; ii += blockDim.x)
		{
			hist[ii] = 0u;
		}
		__syncthreads();

		const unsigned int local_prefix_bits = prefix_bits;
		const unsigned int local_prefix_mask = prefix_mask;
		for (int ii = threadIdx.x; ii < numdata; ii += blockDim.x)
		{
			unsigned int bits = __float_as_uint(batch_powers[ii]);
			if ((bits & local_prefix_mask) == local_prefix_bits)
			{
				atomicAdd(&hist[(bits >> shift) & 0xFFu], 1u);
			}
		}
		__syncthreads();

		if (threadIdx.x == 0)
		{
			unsigned int rank = (unsigned int)target_rank;
			unsigned int running = 0u;
			unsigned int bucket = 0u;

			for (; bucket < 256u; ++bucket)
			{
				unsigned int count = hist[bucket];
				if (running + count > rank)
				{
					break;
				}
				running += count;
			}

			if (bucket >= 256u)
			{
				bucket = 255u;
			}

			prefix_bits |= (bucket << shift);
			prefix_mask |= (0xFFu << shift);
			target_rank -= (int)running;
		}
		__syncthreads();
	}

	if (threadIdx.x == 0)
	{
		const double log2v = 0.69314718055994530942;
		double med = (double)__uint_as_float(prefix_bits);
		norms[batch_id] = (med > 0.0) ? (1.0 / sqrt(med / log2v)) : 0.0;
	}
}

template<int ITEMS>
__global__ void prepare_median_spread_kernel(const fcomplex *fft, long long fft_lobin,
    long long fft_numbins, const long long *lobins, int numdata, fcomplex *output)
{
    constexpr int threads = 128;
    using Sort = cub::BlockRadixSort<unsigned int, threads, ITEMS>;
    __shared__ typename Sort::TempStorage sort_storage;
    __shared__ float scale;
    const long long src0 = lobins[blockIdx.x] - fft_lobin;
    fcomplex data[ITEMS];
    unsigned int keys[ITEMS];
    #pragma unroll
    for (int j = 0; j < ITEMS; j++)
    {
        const int i = j * threads + threadIdx.x;
        const long long src = src0 + i;
        fcomplex v = {0.0f, 0.0f};
        if (i < numdata && src >= 0 && src < fft_numbins)
            v = fft[src];
        data[j] = v;
        keys[j] = i < numdata ? __float_as_uint(v.r * v.r + v.i * v.i) : UINT_MAX;
    }
    // Sort power bits as unsigned keys, as in the existing radix selector.
    // Padding sorts last. Striped output puts rank j * threads + lane in keys[j].
    Sort(sort_storage).SortBlockedToStriped(keys);
    const int mid = (numdata - 1) / 2;
    if (threadIdx.x == mid % threads)
    {
        const double med = __uint_as_float(keys[mid / threads]);
        scale = med > 0.0 ? (float)(1.0 / sqrt(med / 0.69314718055994530942)) : 0.0f;
    }
    __syncthreads();
    // Every input produces one scaled complex followed by three complex zeros.
    float4 *pairs = reinterpret_cast<float4 *>(output) + (size_t)blockIdx.x * numdata * 2;
    #pragma unroll
    for (int j = 0; j < ITEMS; j++)
    {
        const int i = j * threads + threadIdx.x;
        if (i < numdata)
        {
            pairs[2 * i] = make_float4(data[j].r * scale, data[j].i * scale, 0.f, 0.f);
            pairs[2 * i + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}
extern "C" void prepare_median_spread_gpu(const fcomplex *fft, long long lobin,
    long long numbins, const long long *lobins, int numdata, fcomplex *out,
    int batch_size, cudaStream_t stream)
{
    auto kernel = numdata <= 128 ? prepare_median_spread_kernel<1>
                : numdata <= 256 ? prepare_median_spread_kernel<2>
                : numdata <= 512 ? prepare_median_spread_kernel<4>
                                 : prepare_median_spread_kernel<8>;
    kernel<<<batch_size, 128, 0, stream>>>(fft, lobin, numbins, lobins, numdata, out);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void scale_data_by_batch_norms_kernel(fcomplex *data_array, int numdata, int batch_size, const double *norms)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int total = numdata * batch_size;
	if (tid >= total)
	{
		return;
	}

	int batch_id = tid / numdata;
	float norm = (float)norms[batch_id];
	data_array[tid].r *= norm;
	data_array[tid].i *= norm;
}

__global__ void compute_local_power_batch_kernel(const float *powers, float *local_powers, int numdata, int batch_size)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int total = numdata * batch_size;
	const int kern_half_width = NUMLOCPOWAVG / 2 + DELTAAVGBINS;
	const int start_delta = DELTAAVGBINS + 1;
	if (tid >= total)
	{
		return;
	}

	int batch_id = tid / numdata;
	int idx = tid % numdata;
	int base = batch_id * numdata;

	if (idx < kern_half_width || idx >= numdata - kern_half_width)
	{
		local_powers[tid] = 0.0f;
		return;
	}

	float sum = 0.0f;
	for (int delta = start_delta; delta <= kern_half_width; ++delta)
	{
		sum += powers[base + idx - delta];
		sum += powers[base + idx + delta];
	}
	local_powers[tid] = sum / NUMLOCPOWAVG;
}

__global__ void fix_local_power_edges_batch_kernel(float *local_powers, int numdata, int batch_size)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int total = numdata * batch_size;
	const int kern_half_width = NUMLOCPOWAVG / 2 + DELTAAVGBINS;
	if (tid >= total)
	{
		return;
	}

	int batch_id = tid / numdata;
	int idx = tid % numdata;
	int base = batch_id * numdata;

	if (idx < kern_half_width)
	{
		local_powers[tid] = local_powers[base + kern_half_width];
	}
	else if (idx >= numdata - kern_half_width)
	{
		local_powers[tid] = local_powers[base + (numdata - 1 - kern_half_width)];
	}
}

__global__ void scale_data_by_local_power_kernel(fcomplex *data_array, const float *local_powers, int total)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= total)
	{
		return;
	}

	float locpow = local_powers[tid];
	float norm = (locpow > 0.0f) ? rsqrtf(locpow) : 0.0f;
	data_array[tid].r *= norm;
	data_array[tid].i *= norm;
}

__global__ void spread_no_pad_batch_kernel(const fcomplex *data_array, int numdata,
										   fcomplex *result_array, int numresult,
										   int numbetween, int batch_size)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int total = numdata * batch_size;

	if (tid >= total)
	{
		return;
	}

	int batch_id = tid / numdata;
	int data_idx = tid % numdata;
	int numtoplace = numresult / numbetween;
	if (data_idx >= numtoplace)
	{
		return;
	}

	result_array[batch_id * numresult + data_idx * numbetween] = data_array[tid];
}

__global__ void spread_no_pad_zero_batch_kernel(const fcomplex *data_array, int numdata,
												fcomplex *result_array, int numresult,
												int numbetween, int batch_size)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int total = numresult * batch_size;

	if (tid >= total)
	{
		return;
	}

	int batch_id = tid / numresult;
	int result_idx = tid % numresult;
	int data_idx = result_idx / numbetween;
	fcomplex value;

	value.r = 0.0f;
	value.i = 0.0f;
	if ((result_idx % numbetween) == 0 && data_idx < numdata)
	{
		value = data_array[batch_id * numdata + data_idx];
	}
	result_array[tid] = value;
}

extern "C" void spread_no_pad_batch_gpu(const fcomplex *data_array, int numdata,
										 fcomplex *result_array, int numresult,
										 int numbetween, int batch_size,
										 cudaStream_t stream)
{
	int threads = 512;
	int total = numdata * batch_size;
	int blocks = (total + threads - 1) / threads;

	spread_no_pad_batch_kernel<<<blocks, threads, 0, stream>>>(
		data_array, numdata, result_array, numresult, numbetween, batch_size);

	CUDA_CHECK(cudaGetLastError());
}

extern "C" void spread_no_pad_zero_batch_gpu(const fcomplex *data_array, int numdata,
											 fcomplex *result_array, int numresult,
											 int numbetween, int batch_size,
											 cudaStream_t stream)
{
	int threads = 512;
	int total = numresult * batch_size;
	int blocks = (total + threads - 1) / threads;

	spread_no_pad_zero_batch_kernel<<<blocks, threads, 0, stream>>>(
		data_array, numdata, result_array, numresult, numbetween, batch_size);

	CUDA_CHECK(cudaGetLastError());
}

extern "C" void forward_fft_batch(int fftlen, fcomplex *pdata_array, int batch_size, cudaStream_t stream)
{
	cufftHandle cu_plan = get_or_create_cufft_plan(fftlen, batch_size, stream);
	CHECK_CUFFT_ERRORS(cufftExecC2C(cu_plan,
									   (cufftComplex *)pdata_array,
									   (cufftComplex *)pdata_array,
									   CUFFT_FORWARD));
}

extern "C" void normalize_fourier_amplitudes_batch_gpu(fcomplex *data_array, int numdata, int batch_size, float nph, int norm_type,
													   float *powers_work, float *local_powers_work, double *norms_work,
													   cudaStream_t stream, int powers_precomputed)
{
	int total = numdata * batch_size;
	int threads = 256;
	int blocks = (total + threads - 1) / threads;

	if (nph > 0.0f)
	{
		double norm = 1.0 / sqrt((double)nph);
		scale_data_by_constant_norm_kernel<<<blocks, threads, 0, stream>>>(data_array, total, norm);
		CUDA_CHECK(cudaGetLastError());
		return;
	}

	if (!powers_precomputed)
	{
		compute_power_batch_kernel<<<blocks, threads, 0, stream>>>(data_array, powers_work, total);
		CUDA_CHECK(cudaGetLastError());
	}

	if (norm_type == 0)
	{
		select_block_median_norms_radix_kernel<<<batch_size, threads, 0, stream>>>(powers_work, norms_work, numdata, batch_size);
		scale_data_by_batch_norms_kernel<<<blocks, threads, 0, stream>>>(data_array, numdata, batch_size, norms_work);
		CUDA_CHECK(cudaGetLastError());
		return;
	}

	compute_local_power_batch_kernel<<<blocks, threads, 0, stream>>>(powers_work, local_powers_work, numdata, batch_size);
	fix_local_power_edges_batch_kernel<<<blocks, threads, 0, stream>>>(local_powers_work, numdata, batch_size);
	scale_data_by_local_power_kernel<<<blocks, threads, 0, stream>>>(data_array, local_powers_work, total);
	CUDA_CHECK(cudaGetLastError());
}

__global__ void powers_init(long nhgts, long nrows, long ncols, float ***c)
{
	long i, j;
	for (j = 1; j < nrows; j++)
	{
		c[0][j] = c[0][j - 1] + ncols;
	}

	for (i = 1; i < nhgts; i++)
	{
		c[i] = c[i - 1] + nrows;
		c[i][0] = c[i - 1][0] + nrows * ncols;
		for (j = 1; j < nrows; j++)
		{
			c[i][j] = c[i][j - 1] + ncols;
		}
	}
}

float ***gen_f3Darr_cu(long nhgts, long nrows, long ncols, cudaStream_t stream)
{
	float ***c;

	CUDA_CHECK(cudaMallocManaged(&c, (size_t)(nhgts * sizeof(float **))));

	CUDA_CHECK(cudaMallocManaged(&c[0], (size_t)((nhgts * nrows) * sizeof(float *))));

	CUDA_CHECK(cudaMallocManaged(&c[0][0], (size_t)((nhgts * nrows * ncols) * sizeof(float))));

	powers_init<<<1, 1, 0, stream>>>(nhgts, nrows, ncols, c);

	CUDA_CHECK(cudaGetLastError());

	return c;
}

__device__ __forceinline__ double calc_required_r_cu(double harm_fract, double rfull)
/* Calculate the 'r' you need for a subharmonic. */
{
	return rint(ACCEL_RDR * rfull * harm_fract) * ACCEL_DR;
}

__device__ __forceinline__ int index_from_r_cu(double r, double lor)
/* Return an index for a Fourier Freq given an array that */
/* has stepsize ACCEL_DR and low freq 'lor'.              */
{
	return (int)((r - lor) * ACCEL_RDR + DBLCORRECT);
}

__global__ void prepare_subharm_batch_metadata_kernel(double obs_rlo,
													  int batch_start_index,
													  int corr_uselen,
													  int binoffset,
													  double harm_fract,
													  double *fullrlo_out,
													  long long *lobin_out,
													  int batch_size)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= batch_size)
		return;

	double rstep = (double)corr_uselen * ACCEL_DR;
	double fullrlo = (double)((float)(obs_rlo + (double)(batch_start_index + b) * rstep));
	double drlo = calc_required_r_cu(harm_fract, fullrlo);
	long long rlo = (long long)floor(drlo);

	fullrlo_out[b] = fullrlo;
	lobin_out[b] = rlo - (long long)binoffset;
}

extern "C" void prepare_subharm_batch_metadata_gpu(double obs_rlo,
												   int batch_start_index,
												   int corr_uselen,
												   int binoffset,
												   double harm_fract,
												   double *fullrlo_out,
												   long long *lobin_out,
												   int batch_size,
												   cudaStream_t stream)
{
	int threads = 256;
	int blocks = (batch_size + threads - 1) / threads;

	prepare_subharm_batch_metadata_kernel<<<blocks, threads, 0, stream>>>(
		obs_rlo, batch_start_index, corr_uselen, binoffset, harm_fract,
		fullrlo_out, lobin_out, batch_size);

	CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ int calc_required_w_cu(double harm_fract, double wfull)
/* Calculate the maximum 'w' needed for the given subharmonic  */
/* harm_fract = harmnum / numharm if the       */
/* 'w' at the fundamental harmonic is 'wfull'. */
{
	return NEAREST_INT(ACCEL_RDW * wfull * harm_fract) * ACCEL_DW;
}

__device__ __forceinline__ int index_from_w_cu(double w, double low)
/* Return an index for a Fourier Fdotdot given an array that */
/* has stepsize ACCEL_DW and low freq dotdot 'low'.              */
{
	return (int)((w - low) * ACCEL_RDW + DBLCORRECT);
}

__global__ void build_rinds_batch_kernel(const double *fullrlo_array,
										 const long long *lobin_array,
										 int corr_uselen,
										 int binoffset,
										 double harm_fract,
										 unsigned short *rinds_out,
										 int batch_size)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int total = batch_size * corr_uselen;

	if (tid >= total)
		return;

	int batch = tid / corr_uselen;
	int ii = tid - batch * corr_uselen;
	double rr = fullrlo_array[batch] + ii * ACCEL_DR;
	double subr = calc_required_r_cu(harm_fract, rr);
	double rlo = (double)(lobin_array[batch] + binoffset);

	rinds_out[tid] = (unsigned short)index_from_r_cu(subr, rlo);
}

extern "C" void build_rinds_batch_gpu(const double *fullrlo_array_dev,
									  const long long *lobin_array_dev,
									  int corr_uselen,
									  int binoffset,
									  double harm_fract,
									  unsigned short *rinds_out,
									  int batch_size,
									  cudaStream_t stream)
{
	int total = batch_size * corr_uselen;
	int threads = 256;
	int blocks = (total + threads - 1) / threads;

	build_rinds_batch_kernel<<<blocks, threads, 0, stream>>>(fullrlo_array_dev,
															  lobin_array_dev,
															  corr_uselen,
															  binoffset,
															  harm_fract,
															  rinds_out,
																  batch_size);
	CUDA_CHECK(cudaGetLastError());
}

/* Same arithmetic as prepare_subharm_batch_metadata_kernel.  Flatten
 * subharmonic tasks in their existing stage order so the input buffers can
 * be consumed directly by batched median/spread and forward cuFFT. */
__global__ void prepare_grouped_subharm_metadata_kernel(
    const AccelFftAccumulateTask *tasks, int task_count, int stage,
    double obs_rlo, int batch_start_index, int corr_uselen,
    double *fullrlo_out, long long *lobin_out, int batch_size)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= task_count * batch_size)
        return;
    int t = row / batch_size;
    int b = row - t * batch_size;
    double harm_fract = (double)(2 * t + 1) / (double)(1 << stage);
    double rstep = (double)corr_uselen * ACCEL_DR;
    double fullrlo = (double)((float)(obs_rlo + (double)(batch_start_index + b) * rstep));
    double drlo = calc_required_r_cu(harm_fract, fullrlo);
    fullrlo_out[row] = fullrlo;
    lobin_out[row] = (long long)floor(drlo) - tasks[t].binoffset;
}

extern "C" void prepare_grouped_subharm_metadata_gpu(
    const AccelFftAccumulateTask *tasks, int task_count, int stage,
    double obs_rlo, int batch_start_index, int corr_uselen,
    double *fullrlo, long long *lobins, int batch_size, cudaStream_t stream)
{
    int threads = 256;
    int blocks = (task_count * batch_size + threads - 1) / threads;
    prepare_grouped_subharm_metadata_kernel<<<blocks, threads, 0, stream>>>(
        tasks, task_count, stage, obs_rlo, batch_start_index, corr_uselen,
        fullrlo, lobins, batch_size);
    CUDA_CHECK(cudaGetLastError());
}

/* Build each uncached map directly in its existing subharmonic slot. */
__global__ void build_grouped_rinds_kernel(
    const AccelFftAccumulateTask *tasks, int stage, const double *fullrlo,
    const long long *lobins, int corr_uselen, int batch_size,
    unsigned int rebuild_mask)
{
    int t = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (!(rebuild_mask & (1U << t)) || tid >= batch_size * corr_uselen)
        return;
    int b = tid / corr_uselen;
    int ii = tid - b * corr_uselen;
    int row = t * batch_size + b;
    double harm_fract = (double)(2 * t + 1) / (double)(1 << stage);
    double rr = fullrlo[row] + ii * ACCEL_DR;
    double subr = calc_required_r_cu(harm_fract, rr);
    double rlo = (double)(lobins[row] + tasks[t].binoffset);
    tasks[t].rinds[tid] = (unsigned short)index_from_r_cu(subr, rlo);
}

extern "C" void build_grouped_rinds_gpu(
    const AccelFftAccumulateTask *tasks, int task_count, int stage,
    const double *fullrlo, const long long *lobins, int corr_uselen,
    int batch_size, unsigned int rebuild_mask, cudaStream_t stream)
{
    int threads = 256;
    dim3 blocks((batch_size * corr_uselen + threads - 1) / threads, task_count);
    build_grouped_rinds_kernel<<<blocks, threads, 0, stream>>>(
        tasks, stage, fullrlo, lobins, corr_uselen, batch_size, rebuild_mask);
    CUDA_CHECK(cudaGetLastError());
}

__device__ double devlpl(double a[], double *x)
{
	double term = a[4];
	for (int i = 3; i >= 0; i--)
		term = a[i] + term * *x;
	return term;
}

__device__ double stvaln(double *p)
{
	double xden[5] = {
		0.993484626060e-1, 0.588581570495e0, 0.531103462366e0, 0.103537752850e0,
		0.38560700634e-2};
	double xnum[5] = {
		-0.322232431088e0, -1.000000000000e0, -0.342242088547e0, -0.204231210245e-1,
		-0.453642210148e-4};
	// int K1 = 5;
	double sign, y, z;

	if (*p <= 0.5e0)
	{
		sign = -1.0e0;
		z = *p;
	}
	else
	{
		sign = 1.0e0;
		z = 1.0e0 - *p;
	}

	y = sqrt(-(2.0e0 * log(z)));
	double result = y + devlpl(xnum, &y) / devlpl(xden, &y);
	return sign * result;
}

__device__ double fifdint(double a)
/* a     -     number to be truncated */
{
	long temp;
	temp = (long)(a);
	return (double)(temp);
}

__device__ void cumnor(double *arg, double *result, double *ccum)
{
	static const double a[5] = {
		2.2352520354606839287e00, 1.6102823106855587881e02, 1.0676894854603709582e03,
		1.8154981253343561249e04, 6.5682337918207449113e-2};
	static const double b[4] = {
		4.7202581904688241870e01, 9.7609855173777669322e02, 1.0260932208618978205e04,
		4.5507789335026729956e04};
	static const double c[9] = {
		3.9894151208813466764e-1, 8.8831497943883759412e00, 9.3506656132177855979e01,
		5.9727027639480026226e02, 2.4945375852903726711e03, 6.8481904505362823326e03,
		1.1602651437647350124e04, 9.8427148383839780218e03, 1.0765576773720192317e-8};
	static const double d[8] = {
		2.2266688044328115691e01, 2.3538790178262499861e02, 1.5193775994075548050e03,
		6.4855582982667607550e03, 1.8615571640885098091e04, 3.4900952721145977266e04,
		3.8912003286093271411e04, 1.9685429676859990727e04};
	static const double half = 0.5e0;
	static const double p[6] = {
		2.1589853405795699e-1, 1.274011611602473639e-1, 2.2235277870649807e-2,
		1.421619193227893466e-3, 2.9112874951168792e-5, 2.307344176494017303e-2};
	static const double one = 1.0e0;
	static const double q[5] = {
		1.28426009614491121e00, 4.68238212480865118e-1, 6.59881378689285515e-2,
		3.78239633202758244e-3, 7.29751555083966205e-5};
	static const double sixten = 1.60e0;
	static const double sqrpi = 3.9894228040143267794e-1;
	static const double thrsh = 0.66291e0;
	static const double root32 = 5.656854248e0;
	static const double zero = 0.0e0;
	double del, eps, temp, x, xden, xnum, y, xsq, min;
	/*
	------------------------------------------------------------------
	  Machine dependent constants
	------------------------------------------------------------------
	*/
	eps = pow(2.0, -52.0) * 0.5e0;
	double binv = 1.0 / 2;
	min = pow(2.0, -1019.0) * binv * binv * binv;
	x = *arg;
	y = fabs(x);
	if (y <= thrsh)
	{
		/*
		------------------------------------------------------------------
		  Evaluate  anorm  for  |X| <= 0.66291
		------------------------------------------------------------------
		*/
		xsq = zero;
		if (y > eps)
			xsq = x * x;
		xnum = a[4] * xsq;
		xden = xsq;
		for (int i = 0; i < 3; i++)
		{
			xnum = (xnum + a[i]) * xsq;
			xden = (xden + b[i]) * xsq;
		}
		*result = x * (xnum + a[3]) / (xden + b[3]);
		temp = *result;
		*result = half + temp;
		*ccum = half - temp;
	}
	/*
	------------------------------------------------------------------
	  Evaluate  anorm  for 0.66291 <= |X| <= sqrt(32)
	------------------------------------------------------------------
	*/
	else if (y <= root32)
	{
		xnum = c[8] * y;
		xden = y;
		for (int i = 0; i < 7; i++)
		{
			xnum = (xnum + c[i]) * y;
			xden = (xden + d[i]) * y;
		}
		*result = (xnum + c[7]) / (xden + d[7]);
		xsq = fifdint(y * sixten) / sixten;
		del = (y - xsq) * (y + xsq);
		*result = exp(-(xsq * xsq * half)) * exp(-(del * half)) * *result;
		*ccum = one - *result;
		if (x > zero)
		{
			temp = *result;
			*result = *ccum;
			*ccum = temp;
		}
	}
	/*
	------------------------------------------------------------------
	  Evaluate  anorm  for |X| > sqrt(32)
	------------------------------------------------------------------
	*/
	else
	{
		*result = zero;
		xsq = one / (x * x);
		xnum = p[5] * xsq;
		xden = xsq;
		for (int i = 0; i < 4; i++)
		{
			xnum = (xnum + p[i]) * xsq;
			xden = (xden + q[i]) * xsq;
		}
		*result = xsq * (xnum + p[4]) / (xden + q[4]);
		*result = (sqrpi - *result) / y;
		xsq = fifdint(x * sixten) / sixten;
		del = (x - xsq) * (x + xsq);
		*result = exp(-(xsq * xsq * half)) * exp(-(del * half)) * *result;
		*ccum = one - *result;
		if (x > zero)
		{
			temp = *result;
			*result = *ccum;
			*ccum = temp;
		}
	}
	if (*result < min)
		*result = 0.0e0;
	if (*ccum < min)
		*ccum = 0.0e0;
}

__device__ double dinvnr(double *p, double *q)
{
	const int maxit = 100;
	const double eps = 1.0e-13;
	const double r2pi = 0.3989422804014326e0;
	const double nhalf = -0.5e0;
#define dennor(x) (r2pi * exp(nhalf * (x) * (x)))

	double pp = (*p <= *q) ? *p : *q; // Find the minimum value between p and q
	double strtx = stvaln(&pp);
	double xcur = strtx;
	double cum, ccum, dx;
	double result;

	// NEWTON ITERATIONS
	for (int i = 1; i <= maxit; i++)
	{
		cumnor(&xcur, &cum, &ccum);
		dx = (cum - pp) / dennor(xcur);
		xcur -= dx;
		if (fabs(dx / xcur) < eps)
		{
			result = xcur; // If the NEWTON iteration succeeds
			break;
		}

		if (i == maxit)
		{ // If the loop ends and the accuracy requirement is still not met, the NEWTON iteration is considered to have failed
			result = strtx;
		}
	}

	// In the case where p>q, the sign of the result needs to be adjusted
	if (*p > *q)
	{
		result = -result;
	}

	return result;
#undef dennor
}

__device__ void cdfnor2(double *p, double *q, double *x)
{
	double pq = *p + *q;

	double z = dinvnr(p, q);
	*x = z;
}

__device__ double extended_equiv_gaussian_sigma(double logp)
{
	double t, num, denom;

	t = sqrt(-2.0 * logp);
	num = 2.515517 + t * (0.802853 + t * 0.010328);
	denom = 1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308));
	return t - num / denom;
}

__device__ double equivalent_gaussian_sigma2(double logp)
/* Return the approximate significance in Gaussian sigmas */
/* corresponding to a natural log probability logp        */
{
	double x;
	if (logp < -600.0)
	{
		x = extended_equiv_gaussian_sigma(logp);
	}
	else
	{
		// int status;
		double p, q;
		q = exp(logp);
		p = 1.0 - q;
		x = dinvnr(&p, &q);
	}
	if (x < 0.0)
		return 0.0;
	else
		return x;
}

__device__ double log_asymtotic_incomplete_gamma(double a, double z)

/*
  log_asymtotic_incomplete_gamma(double a, double z):
	  Return the natural log of the incomplete gamma function in
		  its asymtotic limit as z->infty.  This is from Abramowitz
		  and Stegun eqn 6.5.32.
*/
{
	double x = 1.0, newxpart = 1.0, term = 1.0;
	int ii = 1;
	while (fabs(newxpart) > 1e-15)
	{
		term *= (a - ii);
		newxpart = term / pow(z, (double)ii);
		x += newxpart;
		ii += 1;
	}
	return (a - 1.0) * log(z) - z + log(x);
}

__device__ double log_asymtotic_gamma(double z)
/*
  log_asymtotic_gamma(double z):
	  Return the natural log of the gamma function in its asymtotic limit
		  as z->infty.  This is from Abramowitz and Stegun eqn 6.1.41.
*/
{
	double x, y;
	x = (z - 0.5) * log(z) - z + 0.91893853320467267;
	y = 1.0 / (z * z);
	x += (((-5.9523809523809529e-4 * y + 7.9365079365079365079365e-4) * y - 2.7777777777777777777778e-3) * y + 8.3333333333333333333333e-2) / z;
	return x;
}

__device__ double fifdmax1(double a, double b)
/* a     -      first number */
/* b     -      second number */
{
	if (a < b)
		return b;
	else
		return a;
}

__device__ double Xgamm(double *a)
{
	double d = .41893853320467274178e0;
	double pi = 3.1415926535898e0;
	double r1 = .820756370353826e-03;
	double r2 = -.595156336428591e-03;
	double r3 = .793650663183693e-03;
	double r4 = -.277777777770481e-02;
	double r5 = .833333333333333e-01;
	double p[7] = {
		.539637273585445e-03, .261939260042690e-02, .204493667594920e-01,
		.730981088720487e-01, .279648642639792e+00, .553413866010467e+00, 1.0e0};
	double q[7] = {
		-.832979206704073e-03, .470059485860584e-02, .225211131035340e-01,
		-.170458969313360e+00, -.567902761974940e-01, .113062953091122e+01, 1.0e0};
	double result, bot, g, lnx, s, t, top, w, x, z;

	x = *a;
	if (fabs(*a) < 15.0e0)
	{
		t = 1.0e0;
		for (int j = 1; j <= (int)(*a) - 1; ++j)
		{
			x -= 1.0e0;
			t *= x;
		}

		top = p[0];
		bot = q[0];
		for (int i = 1; i < 7; ++i)
		{
			top = p[i] + x * top;
			bot = q[i] + x * bot;
		}
		result = (*a < 1.0e0) ? (top / bot) / t : t * (top / bot);
	}
	else
	{
		if (fabs(*a) >= 1.e3)
			return 0.0;
		t = 1.0e0 / (x * x);
		g = ((((r1 * t + r2) * t + r3) * t + r4) * t + r5) / x;
		lnx = log(x);
		z = x;
		g = d + g + (z - 0.5e0) * (lnx - 1.e0);
		result = exp(g);
		if (*a < 0.0e0)
			result = 1.0e0 / (result * s) / x;
	}
	return result;
}

__device__ long fifidint(double a)
/* a - number to be truncated */
{
	return (long)(a);
}

__device__ double gam1(double *a)
{
	double s1 = .273076135303957e+00;
	double s2 = .559398236957378e-01;
	double p[7] = {
		.577215664901533e+00, -.409078193005776e+00, -.230975380857675e+00,
		.597275330452234e-01, .766968181649490e-02, -.514889771323592e-02,
		.589597428611429e-03};
	double q[5] = {
		.100000000000000e+01, .427569613095214e+00, .158451672430138e+00,
		.261132021441447e-01, .423244297896961e-02};

	double gam1, bot, t, top, w;

	double x = *a;
	x = x - 1.0;
	if (x == 0)
	{
		gam1 = 0.0e0;
	}
	else
	{
		top = (((((p[6] * x + p[5]) * x + p[4]) * x + p[3]) * x + p[2]) * x + p[1]) * x + p[0];
		bot = (((q[4] * x + q[3]) * x + q[2]) * x + q[1]) * x + 1.0e0;
		w = top / bot;
		gam1 = x / *a * (w - 0.5e0 - 0.5e0);
	}

	return gam1;
}

__device__ void gratio2(double *a, double *x, double *ans, double *qans)
{
	int i, max, m, n;
	double wk[20];
	double e, acc, e0, x0, t1, u, r, amn, t, sum, c;

	e = pow(2.0, -52.0);

	if (*a * *x == 0.0e0)
	{
		*ans = 1.0e0;
		*qans = 0.0e0;
		return;
	}
	acc = fifdmax1(5.e-15, e);
	e0 = .25e-3;
	x0 = 31.0e0;

	if (*a >= 20.0e0 && (*a > *x || *x >= x0))
	{
		t1 = *a * log(*x) - *x;
		r = exp(t1) / Xgamm(a);
	}
	else
	{
		i = (int)(*a);
		sum = exp(-*x);
		t = sum;
		n = 1;
		c = 0.0e0;
		while (n != i)
		{
			n += 1;
			c += 1.0e0;
			t = *x * t / c;
			sum += t;
		}
		*qans = sum;
		*ans = 0.5e0 + (0.5e0 - *qans);
		return;
	}
	if (r != 0.0e0)
	{
		amn = *a - 1.0e0;
		t = amn / *x;
		wk[0] = t;
		for (n = 2; n <= 20; n++)
		{
			amn -= 1.0e0;
			t *= (amn / *x);
			if (fabs(t) <= 1.e-3)
				break;
			wk[n - 1] = t;
		}
		sum = t;
		while (fabs(t) > acc)
		{
			amn -= 1.0e0;
			t *= (amn / *x);
			sum += t;
		}
		max = n - 1;
		for (m = 1; m <= max; m++)
		{
			n -= 1;
			sum += wk[n - 1];
		}
		*qans = r / *x * (1.0e0 + sum);
		*ans = 0.5e0 + (0.5e0 - *qans);
	}
}

__device__ void cdfchi2(double *p, double *q, double *x, double *df)
{
	double a, xx;
	a = *df * 0.5e0;
	xx = *x * 0.5e0;
	if (xx <= 0.0e0)
	{
		*p = 0.0e0;
		*q = 1.0e0;
	}
	else
	{
		// x is greater than 0, call the gratio routine
		gratio2(&a, &xx, p, q);
	}
}

__device__ double chi2_logp(double chi2, double dof)
/* Return the natural log probability corresponding to a chi^2 value */
/* of chi2 given dof degrees of freedom. */
{
	double logp;
	if (chi2 / dof > 15.0 || (dof > 150.0 && chi2 / dof > 6.0))
	{
		logp = log_asymtotic_incomplete_gamma(0.5 * dof, 0.5 * chi2) -
			   log_asymtotic_gamma(0.5 * dof);
	}
	else
	{
		double p, q, df = dof, x = chi2;
		cdfchi2(&p, &q, &x, &df);
		logp = log(q);
	}
	return logp;
}

__device__ float candidate_sigma_cu(float power, int numsum, float numtrials)
{
	if (power <= 0.0f)
	{
		return 0.0f;
	}
	// 使用 double 进行中间计算以提高精度
	double chi2 = 2.0 * (double)power;
	double dof = 2.0 * (double)numsum;
	double logp = chi2_logp(chi2, dof);
	// Correct for numtrials - 使用 double 精度 log
	logp += log((double)numtrials);
	// Convert to sigma
	double sigma = equivalent_gaussian_sigma2(logp);
	return (float)sigma;
}

// Overflow replay emits a contiguous interval from one result slot.
struct AccelHitWindow {
    const unsigned long long *counter;
    long long first;
    long long end;
};
__constant__ AccelHitWindow replay_hit_window;

extern "C" void set_accel_hit_window(const unsigned long long *counter,
                                      long long first, long long end)
{
    const AccelHitWindow window = {counter, first, end};
    CUDA_CHECK(cudaMemcpyToSymbol(replay_hit_window, &window, sizeof(window)));
}

__device__ __forceinline__ int emit_search_hit_cu(
	bool hit,
	long long result_index,
	float power,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	int max_searchnum,
	int *__restrict__ too_large)
{
	unsigned long long int index;

	if (!hit)
		return 0;
	if (replay_hit_window.counter == search_nums &&
		(result_index < replay_hit_window.first || result_index >= replay_hit_window.end))
		return 0;
	index = atomicAdd(search_nums, 1ULL);

	if (index >= (unsigned long long int)max_searchnum)
	{
		*too_large = 1;
		return 1;
	}

	search_results[index].index = result_index;
	search_results[index].pow = power;
	search_results[index].sig = 0.0f;
	return 0;
}

__global__ void finalize_search_sigmas_kernel(SearchValue *__restrict__ search_results,
											  unsigned long long int search_num,
											  long long fundamental_size,
											  long long single_batch_size,
											  int numharmstages)
{
	unsigned long long int tid = (unsigned long long int)blockIdx.x * blockDim.x + threadIdx.x;
	if (tid >= search_num || fundamental_size <= 0 || single_batch_size <= 0 ||
		numharmstages <= 0)
		return;

	long long index = search_results[tid].index;
	long long in_batch_id = index % single_batch_size;
	long long stage_span = (long long)numharmstages * fundamental_size;
	int stage = 0;

	if (in_batch_id < 0)
		in_batch_id += single_batch_size;
	if (stage_span > 0)
		stage = (int)((in_batch_id % stage_span) / fundamental_size);
	if (stage < 0)
		stage = 0;
	if (stage >= numharmstages)
		stage = numharmstages - 1;

	search_results[tid].sig = candidate_sigma_cu(search_results[tid].pow,
												 numharms_device[stage],
												 numindeps_device[stage]);
}

extern "C" void finalize_search_sigmas(SearchValue *search_results,
										unsigned long long int search_num,
										long long fundamental_size,
										long long single_batch_size,
										int numharmstages,
										cudaStream_t stream)
{
	if (search_results == NULL || search_num == 0 ||
		fundamental_size <= 0 || single_batch_size <= 0 ||
		numharmstages <= 0)
		return;

	const int threads = 256;
	unsigned long long int blocks_ull =
		(search_num + (unsigned long long int)threads - 1ULL) /
		(unsigned long long int)threads;
	if (blocks_ull > (unsigned long long int)INT_MAX)
	{
		fprintf(stderr, "Too many search results to finalize: %llu\n",
				(unsigned long long)search_num);
		exit(EXIT_FAILURE);
	}

	accel_nvtx_push("finalize_search_sigmas");
	finalize_search_sigmas_kernel<<<(int)blocks_ull, threads, 0, stream>>>(
		search_results, search_num, fundamental_size, single_batch_size,
		numharmstages);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
}

__global__ void search_accumulated_stage_kernel(
	int fundamental_numrs,
	int fundamental_numzs,
	int fundamental_numws,
	const float *__restrict__ fundamental_powers_flat,
	int stage,
	int numharmstages,
	int fundamental_num,
	long long fundamental_size,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large,
	int kk_start,
	int kk_count)
{
	int f = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x % fundamental_numws;
	int jj = blockIdx.y;
	int kk_local = blockIdx.z * blockDim.x + threadIdx.x;
	int kk = kk_start + kk_local;

	if (stage < 0 || stage >= numharmstages)
		return;

	if (f < fundamental_num && kk_local < kk_count &&
		kk < fundamental_numrs && *too_large == 0)
	{
		int fundamental_plane_offset =
			(ii * fundamental_numzs + jj) * fundamental_numrs;
		int fundamental_index = fundamental_plane_offset + kk;
		const float *fundamental_base =
			fundamental_powers_flat +
			(long long)f * fundamental_size + fundamental_plane_offset;
		float power = __ldg(&fundamental_base[kk]);
		long long hit_index =
			pre_size +
			(long long)f * (long long)numharmstages * fundamental_size +
			(long long)stage * fundamental_size +
			(long long)fundamental_index;

		(void)emit_search_hit_cu(power > powcuts_device[stage], hit_index,
								 power, search_results, search_nums,
								 max_searchnum, too_large);
	}
}

extern "C" void search_accumulated_stage(ffdotpows_cu *fundamentals,
										 int stage,
										 int numharmstages,
										 int fundamental_num,
										 cudaStream_t stream,
										 SearchValue *search_results,
										 unsigned long long int *search_nums,
										 long long pre_size,
										 int proper_batch_size,
										 int max_searchnum,
										 int *too_large,
										 int kk_start,
										 int kk_count)
{
	(void)proper_batch_size;
	if (fundamentals == NULL || fundamental_num <= 0 ||
		kk_count <= 0 || stage < 0 || stage >= numharmstages)
		return;

	int threads = 128;
	ffdotpows_cu *fundamental = &fundamentals[0];
	dim3 gridDim(fundamental->numws * fundamental_num,
				 fundamental->numzs,
				 (kk_count + threads - 1) / threads);
	long long fundamental_size =
		(long long)fundamental->numws *
		(long long)fundamental->numzs *
		(long long)fundamental->numrs;

	accel_nvtx_push("search_accumulated_stage");
	search_accumulated_stage_kernel<<<gridDim, threads, 0, stream>>>(
		fundamental->numrs,
		fundamental->numzs,
		fundamental->numws,
		fundamental->powers,
		stage,
		numharmstages,
		fundamental_num,
		fundamental_size,
		search_results,
		search_nums,
		pre_size,
		max_searchnum,
		too_large,
		kk_start,
		kk_count);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
}

__global__ void fuse_add_search_batch_kernel(
	int fundamental_numrs,
	int fundamental_numzs,
	int fundamental_numws,
	const float *__restrict__ fundamental_powers_flat,
	const SubharmonicMap *__restrict__ subhmap,
	int stages,
	int fundamental_num,
	long long fundamental_size,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int proper_batch_size,
	int max_searchnum,
	int *__restrict__ too_large,
	int kk_start,
	int kk_count)
{
	int f = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x % fundamental_numws;
	int jj = blockIdx.y;
	int kk_local = blockIdx.z * blockDim.x + threadIdx.x;
	int kk = kk_start + kk_local;
	int subh_count = (stages < 31) ? ((1 << stages) - 1) : (ACCEL_MAX_FUSE_SUBHARM_MAPS + 1);
	bool use_shared_subh = (subh_count <= ACCEL_MAX_FUSE_SUBHARM_MAPS);

	__shared__ const unsigned short *shared_rinds[ACCEL_MAX_FUSE_SUBHARM_MAPS];
	__shared__ const float *shared_power_base[ACCEL_MAX_FUSE_SUBHARM_MAPS];

	if (use_shared_subh)
	{
		for (int subh_idx = threadIdx.x; subh_idx < subh_count; subh_idx += blockDim.x)
		{
			SubharmonicMap subh = subhmap[subh_idx * fundamental_num + f];
			int subw = subw_device[subh.harm_fract * fundamental_numws + ii];
			int zind = subh.subharmonic_zinds[jj];
			int wind = ((subw - subh.subharmonic_wlo) / ACCEL_DW);

			shared_rinds[subh_idx] = subh.subharmonic_rinds;
			shared_power_base[subh_idx] =
				subh.subharmonic_powers +
				((wind * subh.subharmonic_numzs + zind) *
				 subh.subharmonic_numrs);
		}
	}
	__syncthreads();

	if (kk_local < kk_count && kk < fundamental_numrs && *too_large == 0)
	{
		int fundamental_plane_offset =
			(ii * fundamental_numzs + jj) * fundamental_numrs;
		int fundamental_index = fundamental_plane_offset + kk;
		const float *fundamental_base =
			fundamental_powers_flat +
			(long long)f * fundamental_size + fundamental_plane_offset;
		float tmp = __ldg(&fundamental_base[kk]);


		int stage = 0;
		long long hit_base =
			(long long)pre_size +
			(long long)f * (long long)(stages + 1) * fundamental_size +
			(long long)fundamental_index;
			long long hit_index = hit_base;
			if (emit_search_hit_cu(tmp > powcuts_device[stage], hit_index, tmp,
								   search_results, search_nums,
								   max_searchnum, too_large))
				return;

		int pre = 0;
#pragma unroll 5
		for (stage = 1; stage <= stages; stage++)
		{
			int harmtosum = 1 << (stage - 1);
			for (int b = 0; b < harmtosum; b++)
			{
				int subh_idx = b + pre;
				const unsigned short *rinds;
				const float *power_base;

				if (use_shared_subh)
				{
					rinds = shared_rinds[subh_idx];
					power_base = shared_power_base[subh_idx];
				}
				else
				{
					SubharmonicMap subh = subhmap[subh_idx * fundamental_num + f];
					int harm_fract = subh.harm_fract;
					int subw = subw_device[harm_fract * fundamental_numws + ii];
					int wind = ((subw - subh.subharmonic_wlo) / ACCEL_DW);
					int zind = subh.subharmonic_zinds[jj];
					rinds = subh.subharmonic_rinds;
					power_base =
						subh.subharmonic_powers +
						((wind * subh.subharmonic_numzs + zind) *
						 subh.subharmonic_numrs);
				}

				int rind = __ldg(&rinds[kk]);
				float subharm_pow = __ldg(&power_base[rind]);

				tmp += subharm_pow;
			}
			pre += harmtosum;

				hit_index = hit_base + (long long)stage * fundamental_size;
				if (emit_search_hit_cu(tmp > powcuts_device[stage], hit_index,
									   tmp, search_results, search_nums,
									   max_searchnum, too_large))
					return;
		}
	}
}

__device__ __forceinline__ float load_stage5_subharm_power(
	const unsigned short *const *__restrict__ rinds,
	const float *const *__restrict__ power_base,
	int subh_idx,
	int kk)
{
	int rind = __ldg(&rinds[subh_idx][kk]);
	return __ldg(&power_base[subh_idx][rind]);
}

__global__ void fuse_add_search_batch_stage5_kernel(
	int fundamental_numrs,
	int fundamental_numzs,
	int fundamental_numws,
	const float *__restrict__ fundamental_powers_flat,
	const SubharmonicMap *__restrict__ subhmap,
	int fundamental_num,
	long long fundamental_size,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large,
	int kk_start,
	int kk_count)
{
	int f = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x % fundamental_numws;
	int jj = blockIdx.y;
	int kk_local = blockIdx.z * blockDim.x + threadIdx.x;
	int kk = kk_start + kk_local;

	__shared__ const unsigned short *shared_rinds[31];
	__shared__ const float *shared_power_base[31];

	for (int subh_idx = threadIdx.x; subh_idx < 31; subh_idx += blockDim.x)
	{
		SubharmonicMap subh = subhmap[subh_idx * fundamental_num + f];
		int subw = subw_device[subh.harm_fract * fundamental_numws + ii];
		int zind = subh.subharmonic_zinds[jj];
		int wind = ((subw - subh.subharmonic_wlo) / ACCEL_DW);

		shared_rinds[subh_idx] = subh.subharmonic_rinds;
		shared_power_base[subh_idx] =
			subh.subharmonic_powers +
			((wind * subh.subharmonic_numzs + zind) *
			 subh.subharmonic_numrs);
	}
	__syncthreads();

	if (kk_local < kk_count && kk < fundamental_numrs && *too_large == 0)
	{
		int fundamental_plane_offset =
			(ii * fundamental_numzs + jj) * fundamental_numrs;
		int fundamental_index = fundamental_plane_offset + kk;
		const float *fundamental_base =
			fundamental_powers_flat +
			(long long)f * fundamental_size + fundamental_plane_offset;
		float tmp = __ldg(&fundamental_base[kk]);
		long long hit_base =
			(long long)pre_size +
			(long long)f * 6LL * fundamental_size +
			(long long)fundamental_index;

			if (emit_search_hit_cu(tmp > powcuts_device[0], hit_base, tmp,
								   search_results, search_nums,
								   max_searchnum, too_large))
				return;

		{
			float p0 = load_stage5_subharm_power(shared_rinds, shared_power_base, 0, kk);
			tmp += p0;

			long long hit_index = hit_base + fundamental_size;
			if (emit_search_hit_cu(tmp > powcuts_device[1], hit_index,
								   tmp, search_results, search_nums,
								   max_searchnum, too_large))
				return;
		}

		{
			float p1 = load_stage5_subharm_power(shared_rinds, shared_power_base, 1, kk);
			float p2 = load_stage5_subharm_power(shared_rinds, shared_power_base, 2, kk);
			tmp += p1;
			tmp += p2;

			long long hit_index = hit_base + 2LL * fundamental_size;
			if (emit_search_hit_cu(tmp > powcuts_device[2], hit_index,
								   tmp, search_results, search_nums,
								   max_searchnum, too_large))
				return;
		}

		{
			float p3 = load_stage5_subharm_power(shared_rinds, shared_power_base, 3, kk);
			float p4 = load_stage5_subharm_power(shared_rinds, shared_power_base, 4, kk);
			float p5 = load_stage5_subharm_power(shared_rinds, shared_power_base, 5, kk);
			float p6 = load_stage5_subharm_power(shared_rinds, shared_power_base, 6, kk);
			tmp += p3;
			tmp += p4;
			tmp += p5;
			tmp += p6;

			long long hit_index = hit_base + 3LL * fundamental_size;
			if (emit_search_hit_cu(tmp > powcuts_device[3], hit_index,
								   tmp, search_results, search_nums,
								   max_searchnum, too_large))
				return;
		}

		{
			float p7 = load_stage5_subharm_power(shared_rinds, shared_power_base, 7, kk);
			float p8 = load_stage5_subharm_power(shared_rinds, shared_power_base, 8, kk);
			float p9 = load_stage5_subharm_power(shared_rinds, shared_power_base, 9, kk);
			float p10 = load_stage5_subharm_power(shared_rinds, shared_power_base, 10, kk);
			float p11 = load_stage5_subharm_power(shared_rinds, shared_power_base, 11, kk);
			float p12 = load_stage5_subharm_power(shared_rinds, shared_power_base, 12, kk);
			float p13 = load_stage5_subharm_power(shared_rinds, shared_power_base, 13, kk);
			float p14 = load_stage5_subharm_power(shared_rinds, shared_power_base, 14, kk);
			tmp += p7;
			tmp += p8;
			tmp += p9;
			tmp += p10;
			tmp += p11;
			tmp += p12;
			tmp += p13;
			tmp += p14;

			long long hit_index = hit_base + 4LL * fundamental_size;
			if (emit_search_hit_cu(tmp > powcuts_device[4], hit_index,
								   tmp, search_results, search_nums,
								   max_searchnum, too_large))
				return;
		}

		{
			float p15 = load_stage5_subharm_power(shared_rinds, shared_power_base, 15, kk);
			float p16 = load_stage5_subharm_power(shared_rinds, shared_power_base, 16, kk);
			float p17 = load_stage5_subharm_power(shared_rinds, shared_power_base, 17, kk);
			float p18 = load_stage5_subharm_power(shared_rinds, shared_power_base, 18, kk);
			float p19 = load_stage5_subharm_power(shared_rinds, shared_power_base, 19, kk);
			float p20 = load_stage5_subharm_power(shared_rinds, shared_power_base, 20, kk);
			float p21 = load_stage5_subharm_power(shared_rinds, shared_power_base, 21, kk);
			float p22 = load_stage5_subharm_power(shared_rinds, shared_power_base, 22, kk);
			float p23 = load_stage5_subharm_power(shared_rinds, shared_power_base, 23, kk);
			float p24 = load_stage5_subharm_power(shared_rinds, shared_power_base, 24, kk);
			float p25 = load_stage5_subharm_power(shared_rinds, shared_power_base, 25, kk);
			float p26 = load_stage5_subharm_power(shared_rinds, shared_power_base, 26, kk);
			float p27 = load_stage5_subharm_power(shared_rinds, shared_power_base, 27, kk);
			float p28 = load_stage5_subharm_power(shared_rinds, shared_power_base, 28, kk);
			float p29 = load_stage5_subharm_power(shared_rinds, shared_power_base, 29, kk);
			float p30 = load_stage5_subharm_power(shared_rinds, shared_power_base, 30, kk);
			tmp += p15;
			tmp += p16;
			tmp += p17;
			tmp += p18;
			tmp += p19;
			tmp += p20;
			tmp += p21;
			tmp += p22;
			tmp += p23;
			tmp += p24;
			tmp += p25;
			tmp += p26;
			tmp += p27;
			tmp += p28;
			tmp += p29;
			tmp += p30;

			long long hit_index = hit_base + 5LL * fundamental_size;
			if (emit_search_hit_cu(tmp > powcuts_device[5], hit_index,
								   tmp, search_results, search_nums,
								   max_searchnum, too_large))
				return;
		}
	}
}

__global__ void pack_subharmonic_map_kernel(
	ffdotpows_cu *desc,
	SubharmonicMap *out,
	int batch_size,
	int harm_index)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx >= batch_size)
		return;

	out[idx].harm_fract = harm_index;
	out[idx].subharmonic_wlo = desc[idx].wlo;
	out[idx].subharmonic_zinds = desc[idx].zinds;
	out[idx].subharmonic_rinds = desc[idx].rinds;
	out[idx].subharmonic_powers = desc[idx].powers;
	out[idx].subharmonic_numzs = desc[idx].numzs;
	out[idx].subharmonic_numrs = desc[idx].numrs;
}

extern "C" extern void pack_subharmonic_maps_from_desc(ffdotpows_cu *desc,
													  SubharmonicMap *out,
													  int batch_size,
													  int harm_index,
													  cudaStream_t stream)
{
	int threads = 128;
	int blocks = (batch_size + threads - 1) / threads;

	if (batch_size <= 0)
		return;

	pack_subharmonic_map_kernel<<<blocks, threads, 0, stream>>>(
		desc, out, batch_size, harm_index);
}

void fuse_add_search_batch(ffdotpows_cu *fundamentals,
						   SubharmonicMap *subhmap,
						   int stages,
						   int fundamental_num,
						   cudaStream_t stream,
						   SearchValue *search_results,
						   unsigned long long int *search_nums,
						   long long pre_size,
						   int proper_batch_size,
						   int max_searchnum,
						   int *too_large,
						   int kk_start,
						   int kk_count)
{
	int threads = 128;
	ffdotpows_cu *fundamental = &fundamentals[0];
	dim3 gridDim(fundamental->numws * fundamental_num, fundamental->numzs, (kk_count + threads - 1) / threads);

	long long fundamental_size = fundamental->numws * fundamental->numzs * fundamental->numrs;

	if (stages == 5 && accel_fuse_stage5_enabled())
	{
		fuse_add_search_batch_stage5_kernel<<<gridDim, threads, 0, stream>>>(
			fundamental->numrs,
			fundamental->numzs,
			fundamental->numws,
			fundamental->powers,
			subhmap,
			fundamental_num,
			fundamental_size,
			search_results,
			search_nums,
			pre_size,
				max_searchnum,
				too_large,
				kk_start,
				kk_count);
	}
	else
	{
		fuse_add_search_batch_kernel<<<gridDim, threads, 0, stream>>>(
			fundamental->numrs,
			fundamental->numzs,
			fundamental->numws,
			fundamental->powers,
			subhmap,
			stages,
			fundamental_num,
			fundamental_size,
			search_results,
			search_nums,
			pre_size,
			proper_batch_size,
				max_searchnum,
				too_large,
				kk_start,
				kk_count);
	}

	CUDA_CHECK(cudaGetLastError());
}

kernel **gen_kernmatrix_cu(int numz, int numw)
{
	kernel **kerns;

	CUDA_CHECK(cudaMallocManaged(&kerns, (size_t)numw * sizeof(kernel *)));

	if (!kerns)
	{
		perror("\nError in 1st malloc() in gen_kernmatrix()");
		printf("\n");
		exit(-1);
	}

	CUDA_CHECK(cudaMallocManaged(&kerns[0], (size_t)((numz * numw) * sizeof(kernel))));

	if (!kerns[0])
	{
		perror("\nError in 2nd malloc() in gen_kernmatrix()");
		printf("\n");
		exit(-1);
	}
	for (int ii = 1; ii < numw; ii++)
	{
		kerns[ii] = kerns[ii - 1] + numz;
	}

	return kerns;
}

// __global__ void pre_fft_kernel_batch_float4(fcomplex *pdata_array, fcomplex *full_tmpdat_array, fcomplex *fkern_gpu,
// 											int batch_size, int ws_len, int zs_len, int fftlen)
// {
// 	extern __shared__ float4 shmem[];
// 	int b = blockIdx.x / ws_len; // batch index
// 	int ii = blockIdx.x % ws_len;
// 	int jj = blockIdx.y;
// 	int kk = blockIdx.z * blockDim.x + threadIdx.x;

// 	if (kk < fftlen / 2) // Since float4 is used, the effective length is half of the original
// 	{
// 		long long batch_offset = (long long)b * (long long)fftlen *
// 								 (long long)ws_len * (long long)zs_len;
// 		long long plane_offset =
// 			((long long)ii * (long long)zs_len + (long long)jj) *
// 			(long long)fftlen;
// 		float4 *pdata = (float4 *)(&pdata_array[b * fftlen]);
// 		float4 *fdata = (float4 *)(&full_tmpdat_array[batch_offset + plane_offset]);
// 		float4 *fkern = (float4 *)(&fkern_gpu[plane_offset]);

// 		// Read the float4 in pdata and fkern, each contains two complex numbers
// 		float4 p = pdata[kk];
// 		float4 k = fkern[kk];

// 		// Perform complex multiplication
// 		float2 p1 = make_float2(p.x, p.y);
// 		float2 k1 = make_float2(k.x, k.y);
// 		float2 p2 = make_float2(p.z, p.w);
// 		float2 k2 = make_float2(k.z, k.w);

// 		// First complex multiplication
// 		float2 res1 = make_float2(p1.x * k1.x + p1.y * k1.y, p1.y * k1.x - p1.x * k1.y);
// 		// Second complex multiplication
// 		float2 res2 = make_float2(p2.x * k2.x + p2.y * k2.y, p2.y * k2.x - p2.x * k2.y);

// 		// Store results into fdata
// 		fdata[kk] = make_float4(res1.x, res1.y, res2.x, res2.y);
// 	}
// }

// every block computes:
//   one batch b
//   one w index ii
//   one k tile
//   Z_TILE of jj
//
// pdata[b, kk] 被 Z_TILE 个 jj 复用。
// 建议先测试 BLOCK_K=128, Z_TILE=4，也就是 512 threads/block。

template<int BLOCK_K, int Z_TILE>
__global__ void pre_fft_kernel_batch_float4(
    const fcomplex *__restrict__ pdata_array,
    fcomplex *__restrict__ full_tmpdat_array,
    const fcomplex *__restrict__ fkern_gpu,
    int batch_size,
    int ws_len,
    int zs_len,
    int fftlen)
{
    __shared__ float4 s_pdata[BLOCK_K];

    const int half_fftlen = fftlen >> 1;
    if (half_fftlen <= 0)
        return;
    const int ktile_count = (half_fftlen + BLOCK_K - 1) / BLOCK_K;

    const int b  = blockIdx.x;
    const int ii = blockIdx.y;

    const int ztile = blockIdx.z / ktile_count;
    const int ktile = blockIdx.z - ztile * ktile_count;

    const int tx = threadIdx.x;   // k-pair index inside tile
    const int ty = threadIdx.y;   // z index inside tile

    const int kk = ktile * BLOCK_K + tx;
    const int jj = ztile * Z_TILE + ty;

    if (b >= batch_size || ii >= ws_len)
        return;

    const bool k_valid = (kk < half_fftlen);
    const bool z_valid = (jj < zs_len);
    const float4 *__restrict__ pdata4 =
        reinterpret_cast<const float4 *>(&pdata_array[(long long)b * fftlen]);

    if (ty == 0 && k_valid) {
        s_pdata[tx] = pdata4[kk];
    }

    __syncthreads();

    if (!k_valid || !z_valid)
        return;

    const long long batch_offset =
        (long long)b * (long long)fftlen *
        (long long)ws_len * (long long)zs_len;

    const long long plane_offset =
        ((long long)ii * (long long)zs_len + (long long)jj) *
        (long long)fftlen;

    const float4 *__restrict__ fkern4 =
        reinterpret_cast<const float4 *>(&fkern_gpu[plane_offset]);

    float4 *__restrict__ fdata4 =
        reinterpret_cast<float4 *>(&full_tmpdat_array[batch_offset + plane_offset]);

    const float4 p = s_pdata[tx];
    const float4 k = fkern4[kk];

    // 原始公式保持不变：
    // res = p * conj(k)
    const float r0 = p.x * k.x + p.y * k.y;
    const float i0 = p.y * k.x - p.x * k.y;

    const float r1 = p.z * k.z + p.w * k.w;
    const float i1 = p.w * k.z - p.z * k.w;

    fdata4[kk] = make_float4(r0, i0, r1, i1);
}


__global__ void after_fft_kernel_batch(float *powers,
									   const fcomplex *full_tmp_array,
									   int offset,
									   float norm, int ws_len, int zs_len,
									   const int *__restrict__ idx_array,
									   const int *__restrict__ rs_len_array,
									   int fftlen, int max_rs_len)
{
	int b = blockIdx.x / ws_len;
	int ii = blockIdx.x % ws_len;
	int jj = blockIdx.y;
	int pair_idx = blockIdx.z * blockDim.x + threadIdx.x;
	int kk0 = pair_idx * 2;

	int rs_len = rs_len_array[b];
	int idx_base = idx_array[b];

	if (jj < zs_len && kk0 < max_rs_len && kk0 < rs_len)
	{
		long long batch_offset = (long long)b * (long long)fftlen *
								 (long long)ws_len * (long long)zs_len;
		long long plane_offset =
			((long long)ii * (long long)zs_len + (long long)jj) *
			(long long)fftlen;
		const fcomplex *output =
			&full_tmp_array[batch_offset + plane_offset + offset];
		int index0 = idx_base + ((ii * zs_len + jj) * rs_len) + kk0;

		if (kk0 + 1 < rs_len)
		{
			float4 v = ((const float4 *)output)[pair_idx];
			powers[index0] = (v.x * v.x + v.y * v.y) * norm;
			powers[index0 + 1] = (v.z * v.z + v.w * v.w) * norm;
		}
		else
		{
			fcomplex value = output[kk0];
			powers[index0] =
				(value.r * value.r + value.i * value.i) * norm;
		}
	}
}

__global__ void after_fft_kernel_batch_wrap(float *powers,
											const fcomplex *full_tmp_array,
											int offset,
											float norm, int ws_len, int zs_len,
											const int *__restrict__ idx_array,
											const int *__restrict__ rs_len_array,
											int fftlen, int max_rs_len)
{
	int b = blockIdx.x / ws_len;
	int ii = blockIdx.x % ws_len;
	int jj = blockIdx.y;
	int kk = blockIdx.z * blockDim.x + threadIdx.x;

	int rs_len = rs_len_array[b];
	int idx_base = idx_array[b];

	if (jj < zs_len && kk < max_rs_len && kk < rs_len)
	{
		long long batch_offset = (long long)b * (long long)fftlen *
								 (long long)ws_len * (long long)zs_len;
		long long plane_offset =
			((long long)ii * (long long)zs_len + (long long)jj) *
			(long long)fftlen;
		int fft_index = offset + kk;
		if (fft_index >= fftlen)
			fft_index %= fftlen;
		fcomplex value =
			full_tmp_array[batch_offset + plane_offset + fft_index];
		int index = idx_base + ((ii * zs_len + jj) * rs_len) + kk;

		powers[index] = (value.r * value.r + value.i * value.i) * norm;
	}
}

// __global__ void after_fft_kernel_batch_padded_fast(float *powers,
// 												   const fcomplex *full_tmp_array,
// 												   int offset, float norm,
// 												   int ws_len, int zs_len,
// 												   int fftlen, int max_rs_len,
// 												   int plane_stride)
// {
// 	int b = blockIdx.x / ws_len;
// 	int ii = blockIdx.x % ws_len;
// 	int jj = blockIdx.y;
// 	int pair_idx = blockIdx.z * blockDim.x + threadIdx.x;
// 	int kk0 = pair_idx * 2;

// 	if (jj < zs_len && kk0 < max_rs_len)
// 	{
// 		long long batch_offset = (long long)b * (long long)fftlen *
// 								 (long long)ws_len * (long long)zs_len;
// 		long long plane_offset =
// 			((long long)ii * (long long)zs_len + (long long)jj) *
// 			(long long)fftlen;
// 		const fcomplex *output =
// 			&full_tmp_array[batch_offset + plane_offset + offset];
// 		int index0 =
// 			b * plane_stride + ((ii * zs_len + jj) * max_rs_len) + kk0;

// 		if (kk0 + 1 < max_rs_len)
// 		{
// 			float4 v = ((const float4 *)output)[pair_idx];
// 			powers[index0] = (v.x * v.x + v.y * v.y) * norm;
// 			powers[index0 + 1] = (v.z * v.z + v.w * v.w) * norm;
// 		}
// 		else
// 		{
// 			fcomplex value = output[kk0];
// 			powers[index0] =
// 				(value.r * value.r + value.i * value.i) * norm;
// 		}
// 	}
// }
__global__ void after_fft_kernel_batch_padded_fast(
    float *__restrict__ powers,
    const fcomplex *__restrict__ full_tmp_array,
    int offset,
    float norm,
    int ws_len,
    int zs_len,
    int fftlen,
    int max_rs_len,
    long long plane_stride)
{
    const int b  = blockIdx.x / ws_len;
    const int ii = blockIdx.x - b * ws_len;
    const int jj = blockIdx.y;

    const int pair_idx = blockIdx.z * blockDim.x + threadIdx.x;
    const int kk0 = pair_idx << 1;

    if (jj >= zs_len || kk0 >= max_rs_len)
        return;

    const long long batch_offset =
        (long long)b * (long long)fftlen *
        (long long)ws_len * (long long)zs_len;

    const long long plane_offset =
        ((long long)ii * (long long)zs_len + (long long)jj) *
        (long long)fftlen;

    const fcomplex *__restrict__ output =
        &full_tmp_array[batch_offset + plane_offset + offset];

    /* 64-bit global memory offset: b * plane_stride can exceed 2^31 - 1 when batch_size >= 128 */
    const long long index0 =
        (long long)b * plane_stride +
        ((long long)(ii * zs_len + jj) * (long long)max_rs_len) +
        (long long)kk0;

    float p0;

    if (kk0 + 1 < max_rs_len) {
        const float4 v = reinterpret_cast<const float4 *>(output)[pair_idx];
        const float p1 = (v.z * v.z + v.w * v.w) * norm;

        p0 = (v.x * v.x + v.y * v.y) * norm;
        reinterpret_cast<float2 *>(&powers[index0])[0] = make_float2(p0, p1);
	} else {
		const fcomplex v0 = output[kk0];
		p0 = (v0.r * v0.r + v0.i * v0.i) * norm;
		powers[index0] = p0;
	}
}

__global__ void after_fft_kernel_batch_padded_wrap(
	float *__restrict__ powers,
	const fcomplex *__restrict__ full_tmp_array,
	int offset,
	float norm,
	int ws_len,
	int zs_len,
	int fftlen,
	int max_rs_len,
	long long plane_stride)
{
	const int b = blockIdx.x / ws_len;
	const int ii = blockIdx.x - b * ws_len;
	const int jj = blockIdx.y;
	const int kk = blockIdx.z * blockDim.x + threadIdx.x;

	if (jj >= zs_len || kk >= max_rs_len)
		return;

	const long long batch_offset =
		(long long)b * (long long)fftlen *
		(long long)ws_len * (long long)zs_len;
	const long long plane_offset =
		((long long)ii * (long long)zs_len + (long long)jj) *
		(long long)fftlen;
	int fft_index = offset + kk;
	if (fft_index >= fftlen)
		fft_index %= fftlen;

	const fcomplex value =
		full_tmp_array[batch_offset + plane_offset + fft_index];
	const long long index =
		(long long)b * plane_stride + ((long long)(ii * zs_len + jj) * (long long)max_rs_len) + (long long)kk;

	powers[index] = (value.r * value.r + value.i * value.i) * norm;
}

#ifdef ACCEL_HAVE_CUFFTDX
static bool try_dx_regular(int fftlen, int first, int width, int batch, int numws, int numzs,
                           const fcomplex *pdata, const fcomplex *kernels, float *powers,
                           long long stride, cudaStream_t stream);
#endif

template<bool COMPACT>
__global__ void after_fft_accumulate_subharmonic_kernel(
	float *__restrict__ fundamental_powers,
	const fcomplex *__restrict__ full_tmp_array,
	int offset,
	float norm,
	const unsigned short *__restrict__ rinds,
	const unsigned short *__restrict__ zinds,
	int subharmonic_wlo,
	int subharmonic_numws,
	int subharmonic_numzs,
	int subharmonic_numrs,
	int fundamental_numws,
	int fundamental_numzs,
	int fundamental_numrs,
	int fftlen,
	long long fundamental_size,
	int harm_slot_index)
{
	int b = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x - b * fundamental_numws;
	int jj = blockIdx.y;
	int kk = blockIdx.z * blockDim.x + threadIdx.x;

	if (kk >= fundamental_numrs)
		return;

	int subw = subw_device[harm_slot_index * fundamental_numws + ii];
	int wind = (subw - subharmonic_wlo) / ACCEL_DW;
	if (wind < 0 || wind >= subharmonic_numws)
		return;

	int zind = __ldg(&zinds[jj]);
	int rind = __ldg(&rinds[(long long)b * fundamental_numrs + kk]);
	if (zind < 0 || zind >= subharmonic_numzs ||
		rind < 0 || rind >= subharmonic_numrs)
		return;

    const long long row = ((long long)b * subharmonic_numws + wind) * subharmonic_numzs + zind;
    float power;
    if (COMPACT) {
        /* DX already cropped and normalized the regular (b,w,z,r) plane. */
        power = reinterpret_cast<const float *>(full_tmp_array)[row * subharmonic_numrs + rind];
    } else {
        int fft_index = offset + rind;
        if (fft_index >= fftlen)
            fft_index %= fftlen;
        const fcomplex value = full_tmp_array[row * fftlen + fft_index];
        power = (value.r * value.r + value.i * value.i) * norm;
    }

	long long fundamental_index =
		(long long)b * fundamental_size +
		((long long)ii * fundamental_numzs + jj) *
			(long long)fundamental_numrs +
		kk;
	fundamental_powers[fundamental_index] += power;
}

extern "C" void do_fft_batch_accumulate_to_fundamental(
	int fftlen,
	int binoffset,
	ffdotpows_cu *subharmonic_array,
	ffdotpows_cu *fundamental_array,
	fcomplex *pdata_array,
	fcomplex *full_tmpdat_array,
	int batch_size,
	fcomplex *fkern,
	int harm_slot_index,
	cudaStream_t stream)
{
	if (subharmonic_array == NULL || fundamental_array == NULL ||
		batch_size <= 0)
		return;

	accel_nvtx_push("do_fft_batch_accumulate_to_fundamental");
	int sub_numws = subharmonic_array[0].numws;
	int sub_numzs = subharmonic_array[0].numzs;
	int sub_numrs = subharmonic_array[0].numrs;
	int fundamental_numws = fundamental_array[0].numws;
	int fundamental_numzs = fundamental_array[0].numzs;
	int fundamental_numrs = fundamental_array[0].numrs;
	int total_ffts = batch_size * sub_numws * sub_numzs;
	const int offset = binoffset * ACCEL_NUMBETWEEN;
	const float norm = 1.0f / ((float)fftlen * (float)fftlen);

	if (sub_numws <= 0 || sub_numzs <= 0 || sub_numrs <= 0 ||
		fundamental_numws <= 0 || fundamental_numzs <= 0 ||
		fundamental_numrs <= 0 ||
		subharmonic_array[0].rinds == NULL ||
		subharmonic_array[0].zinds == NULL ||
		fundamental_array[0].powers == NULL)
	{
		fprintf(stderr, "Invalid staged accumulator FFT descriptors\n");
		exit(EXIT_FAILURE);
	}
	if (offset < 0 || offset >= fftlen)
	{
		fprintf(stderr,
				"Invalid staged accumulator FFT offset "
				"(fftlen=%d offset=%d sub_numrs=%d)\n",
				fftlen, offset, sub_numrs);
		exit(EXIT_FAILURE);
	}

    bool used_dx = false;
#ifdef ACCEL_HAVE_CUFFTDX
    /* Jerk keeps its existing bounded sequential accumulator. Only substitute
     * the IFFT and its compact power write, using the same complex tmp buffer. */
    used_dx = try_dx_regular(fftlen, offset, sub_numrs, batch_size, sub_numws, sub_numzs,
        pdata_array, fkern, reinterpret_cast<float *>(full_tmpdat_array),
        (long long)sub_numws * sub_numzs * sub_numrs, stream);
    if (used_dx) {
        static unsigned reported = 0;
        const unsigned bit = 1u << power_group_index(fftlen);
        if (!(reported & bit)) {
            fprintf(stderr, "[accel_dx] sequential active fftlen=%d batch_reuse=4 numzs=%d numws=%d\n",
                    fftlen, sub_numzs, sub_numws);
            reported |= bit;
        }
    }
#endif
    if (!used_dx) {
		constexpr int PRE_BK = 128;
		constexpr int PRE_ZT = 4;
		cufftHandle cu_plan = get_or_create_cufft_plan(fftlen, total_ffts, stream);

		dim3 threads_pre(PRE_BK, PRE_ZT, 1);
		int half_fftlen = fftlen / 2;
		int ktile_count = (half_fftlen + PRE_BK - 1) / PRE_BK;
		int ztile_count = (sub_numzs + PRE_ZT - 1) / PRE_ZT;
		dim3 blocks_pre(batch_size, sub_numws, ztile_count * ktile_count);

		accel_nvtx_push("pre_fft_kernel");
		pre_fft_kernel_batch_float4<PRE_BK, PRE_ZT>
			<<<blocks_pre, threads_pre, 0, stream>>>(
				pdata_array,
				full_tmpdat_array,
				fkern,
				batch_size,
				sub_numws,
				sub_numzs,
				fftlen);
		accel_nvtx_pop();
		CUDA_CHECK(cudaGetLastError());

		accel_nvtx_push("cufft_inverse");
		CHECK_CUFFT_ERRORS(cufftExecC2C(cu_plan, (cufftComplex *)full_tmpdat_array,
									   (cufftComplex *)full_tmpdat_array,
									   CUFFT_INVERSE));
		accel_nvtx_pop();
    }

	const int threads_after = 128;
	dim3 blocks_after(fundamental_numws * batch_size,
					  fundamental_numzs,
					  (fundamental_numrs + threads_after - 1) / threads_after);
	long long fundamental_size =
		(long long)fundamental_numws *
		(long long)fundamental_numzs *
		(long long)fundamental_numrs;

	accel_nvtx_push("after_fft_accumulate_subharmonic_kernel");
	auto after_fft = used_dx ? after_fft_accumulate_subharmonic_kernel<true>
                             : after_fft_accumulate_subharmonic_kernel<false>;
    after_fft<<<blocks_after, threads_after, 0, stream>>>(
		fundamental_array[0].powers,
		full_tmpdat_array,
		offset,
		norm,
		subharmonic_array[0].rinds,
		subharmonic_array[0].zinds,
		subharmonic_array[0].wlo,
		sub_numws,
		sub_numzs,
		sub_numrs,
		fundamental_numws,
		fundamental_numzs,
		fundamental_numrs,
		fftlen,
		fundamental_size,
		harm_slot_index);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
	accel_nvtx_pop();
}
static void launch_pre_fft_grouped_accumulate_group(
    AccelFftAccumulateTask *tasks_dev, AccelFftPreTile *tiles_dev,
    int tile_count, int fftlen, fcomplex *tmp_array, cudaStream_t stream,
    bool tile_first = false, int pre_bt = ACCEL_GROUPED_PRE_BT);
static void run_cufft_grouped_accumulate_group(
    const char *mode, int stage, int group_idx, int group_count, int fftlen,
    fcomplex *tmp_array, long long total_ffts, long long tmp_base_elems,
    int tile_count, cudaStream_t stream);

__global__ void extract_fourier_amplitudes_batch_many_kernel(const fcomplex *const *__restrict__ fft_data,
															 long long fft_lobin,
															 long long fft_numbins,
															 const long long *__restrict__ lobin_array,
															 int numbins, fcomplex *__restrict__ out,
															 int total_batch,
															 int batch_per_file)
{
	long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)numbins * total_batch;

	if (tid >= total)
		return;

	int batch_id = (int)(tid / numbins);
	int data_idx = (int)(tid % numbins);
	int file_idx = batch_id / batch_per_file;
	const fcomplex *fft = fft_data[file_idx];
	long long src_idx = (lobin_array[batch_id] - fft_lobin) + data_idx;
	fcomplex value = {0.0f, 0.0f};

	if (src_idx >= 0 && src_idx < fft_numbins)
		value = fft[src_idx];

	out[tid] = value;
}

extern "C" void extract_fourier_amplitudes_batch_many_gpu(const fcomplex *const *fft_data,
														  long long fft_lobin,
														  long long fft_numbins,
														  const long long *lobin_array,
														  int numbins, fcomplex *out,
														  int total_batch,
														  int batch_per_file,
														  cudaStream_t stream)
{
	long long total = (long long)numbins * total_batch;
	int threads = 256;
	int blocks = (int)((total + threads - 1) / threads);

	extract_fourier_amplitudes_batch_many_kernel<<<blocks, threads, 0, stream>>>(
		fft_data, fft_lobin, fft_numbins, lobin_array, numbins, out,
		total_batch, batch_per_file);

	CUDA_CHECK(cudaGetLastError());
}

__global__ void extract_fourier_amplitudes_batch_many_power_kernel(const fcomplex *const *__restrict__ fft_data,
																   long long fft_lobin,
																   long long fft_numbins,
																   const long long *__restrict__ lobin_array,
																   int numbins, fcomplex *__restrict__ out,
																   float *__restrict__ powers,
																   int total_batch,
																   int batch_per_file)
{
	long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
	long long total = (long long)numbins * total_batch;

	if (tid >= total)
		return;

	int batch_id = (int)(tid / numbins);
	int data_idx = (int)(tid % numbins);
	int file_idx = batch_id / batch_per_file;
	const fcomplex *fft = fft_data[file_idx];
	long long src_idx = (lobin_array[batch_id] - fft_lobin) + data_idx;
	fcomplex value = {0.0f, 0.0f};

	if (src_idx >= 0 && src_idx < fft_numbins)
		value = fft[src_idx];

	out[tid] = value;
	powers[tid] = value.r * value.r + value.i * value.i;
}

extern "C" void extract_fourier_amplitudes_batch_many_power_gpu(const fcomplex *const *fft_data,
																long long fft_lobin,
																long long fft_numbins,
																const long long *lobin_array,
																int numbins, fcomplex *out,
																float *powers,
																int total_batch,
																int batch_per_file,
																cudaStream_t stream)
{
	long long total = (long long)numbins * total_batch;
	int threads = 256;
	int blocks = (int)((total + threads - 1) / threads);

	extract_fourier_amplitudes_batch_many_power_kernel<<<blocks, threads, 0, stream>>>(
		fft_data, fft_lobin, fft_numbins, lobin_array, numbins, out,
		powers, total_batch, batch_per_file);

	CUDA_CHECK(cudaGetLastError());
}

__global__ void prepare_subharm_batch_metadata_many_kernel(double obs_rlo,
														   int batch_start_index,
														   int corr_uselen,
														   int binoffset,
														   double harm_fract,
														   double *fullrlo_out,
														   long long *lobin_out,
														   int total_batch,
														   int batch_per_file)
{
	int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= total_batch || batch_per_file <= 0)
		return;

	int local_idx = b % batch_per_file;
	double rstep = (double)corr_uselen * ACCEL_DR;
	double fullrlo = (double)((float)(obs_rlo + (double)(batch_start_index + local_idx) * rstep));
	double drlo = calc_required_r_cu(harm_fract, fullrlo);
	long long rlo = (long long)floor(drlo);

	fullrlo_out[b] = fullrlo;
	lobin_out[b] = rlo - (long long)binoffset;
}

extern "C" void prepare_subharm_batch_metadata_many_gpu(double obs_rlo,
														int batch_start_index,
														int corr_uselen,
														int binoffset,
														double harm_fract,
														double *fullrlo_out,
														long long *lobin_out,
														int total_batch,
														int batch_per_file,
														cudaStream_t stream)
{
	if (total_batch <= 0)
		return;

	int threads = 256;
	int blocks = (total_batch + threads - 1) / threads;

	prepare_subharm_batch_metadata_many_kernel<<<blocks, threads, 0, stream>>>(
		obs_rlo, batch_start_index, corr_uselen, binoffset, harm_fract,
		fullrlo_out, lobin_out, total_batch, batch_per_file);

	CUDA_CHECK(cudaGetLastError());
}

__global__ void fuse_add_search_batch_many_kernel(
	int fundamental_numrs,
	int fundamental_numzs,
	int fundamental_numws,
	const float *__restrict__ fundamental_powers_flat,
	const SubharmonicMap *__restrict__ subhmap,
	int stages,
	int total_fundamental_num,
	int batch_per_file,
	long long fundamental_size,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large,
	int kk_start,
	int kk_count)
{
	int f = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x % fundamental_numws;
	int jj = blockIdx.y;
	int kk_local = blockIdx.z * blockDim.x + threadIdx.x;
	int kk = kk_start + kk_local;
	int file_idx = f / batch_per_file;
	int file_f = f - file_idx * batch_per_file;
	int subh_count = (stages < 31) ? ((1 << stages) - 1) : (ACCEL_MAX_FUSE_SUBHARM_MAPS + 1);
	bool use_shared_subh = (subh_count <= ACCEL_MAX_FUSE_SUBHARM_MAPS);

	__shared__ SubharmonicMap shared_subhmap[ACCEL_MAX_FUSE_SUBHARM_MAPS];
	__shared__ unsigned short shared_zinds[ACCEL_MAX_FUSE_SUBHARM_MAPS];
	__shared__ int shared_winds[ACCEL_MAX_FUSE_SUBHARM_MAPS];

	if (use_shared_subh)
	{
		for (int subh_idx = threadIdx.x; subh_idx < subh_count; subh_idx += blockDim.x)
		{
			SubharmonicMap subh = subhmap[subh_idx * total_fundamental_num + f];
			int subw = subw_device[subh.harm_fract * fundamental_numws + ii];

			shared_subhmap[subh_idx] = subh;
			shared_zinds[subh_idx] = subh.subharmonic_zinds[jj];
			shared_winds[subh_idx] = ((subw - subh.subharmonic_wlo) / ACCEL_DW);
		}
	}
	__syncthreads();

	if (kk_local < kk_count && kk < fundamental_numrs && too_large[file_idx] == 0)
	{
		int fundamental_index = matrix_3d_index(ii, jj, kk, fundamental_numzs, fundamental_numrs);
		float tmp = __ldg(&fundamental_powers_flat[f * fundamental_size + fundamental_index]);
		SearchValue *file_results = search_results + (long long)file_idx * max_searchnum;
		unsigned long long int *file_count = search_nums + file_idx;
		int *file_too_large = too_large + file_idx;

		int stage = 0;
		long long hit_index = (long long)(pre_size) +
							  (long long)(stage * fundamental_size +
										  file_f * (stages + 1) * fundamental_size +
										  fundamental_index);
			if (emit_search_hit_cu(tmp > powcuts_device[stage], hit_index, tmp,
								   file_results, file_count, max_searchnum,
								   file_too_large))
				return;

		int pre = 0;
#pragma unroll 5
		for (stage = 1; stage <= stages; stage++)
		{
			int harmtosum = 1 << (stage - 1);
			for (int b = 0; b < harmtosum; b++)
			{
				int subh_idx = b + pre;
				SubharmonicMap subh;
				int wind;
				int zind;

				if (use_shared_subh)
				{
					subh = shared_subhmap[subh_idx];
					wind = shared_winds[subh_idx];
					zind = shared_zinds[subh_idx];
				}
				else
				{
					subh = subhmap[subh_idx * total_fundamental_num + f];
					int harm_fract = subh.harm_fract;
					int subw = subw_device[harm_fract * fundamental_numws + ii];
					wind = ((subw - subh.subharmonic_wlo) / ACCEL_DW);
					zind = subh.subharmonic_zinds[jj];
				}

				int rind = __ldg(&subh.subharmonic_rinds[kk]);
				int subharmonic_index = matrix_3d_index(wind, zind, rind,
														subh.subharmonic_numzs,
														subh.subharmonic_numrs);
				float subharm_pow = __ldg(&subh.subharmonic_powers[subharmonic_index]);

				tmp += subharm_pow;
			}
			pre += harmtosum;

			hit_index = (long long)(pre_size) +
						(long long)(stage * fundamental_size +
									file_f * (stages + 1) * fundamental_size +
									fundamental_index);
				if (emit_search_hit_cu(tmp > powcuts_device[stage], hit_index,
									   tmp, file_results, file_count,
									   max_searchnum, file_too_large))
					return;
		}
	}
}

void fuse_add_search_batch_many(ffdotpows_cu *fundamentals,
								SubharmonicMap *subhmap,
								int stages,
								int batch_per_file,
								int file_count,
								cudaStream_t stream,
								SearchValue *search_results,
								unsigned long long int *search_nums,
								long long pre_size,
								int proper_batch_size,
								int max_searchnum,
								int *too_large,
								int kk_start,
								int kk_count)
{
	(void)proper_batch_size;
	int threads = 128;
	ffdotpows_cu *fundamental = &fundamentals[0];
	int total_fundamental_num = batch_per_file * file_count;
	dim3 gridDim(fundamental->numws * total_fundamental_num,
				 fundamental->numzs,
				 (kk_count + threads - 1) / threads);

	long long fundamental_size = fundamental->numws * fundamental->numzs * fundamental->numrs;

	fuse_add_search_batch_many_kernel<<<gridDim, threads, 0, stream>>>(
		fundamental->numrs,
		fundamental->numzs,
		fundamental->numws,
		fundamental->powers,
		subhmap,
		stages,
		total_fundamental_num,
		batch_per_file,
		fundamental_size,
		search_results,
		search_nums,
		pre_size,
			max_searchnum,
			too_large,
			kk_start,
			kk_count);

	CUDA_CHECK(cudaGetLastError());
}

__global__ void search_accumulated_stage_many_kernel(
	int fundamental_numrs,
	int fundamental_numzs,
	int fundamental_numws,
	const float *__restrict__ fundamental_powers_flat,
	int stage,
	int numharmstages,
	int total_fundamental_num,
	int batch_per_file,
	long long fundamental_size,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large,
	int kk_start,
	int kk_count)
{
	int f = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x % fundamental_numws;
	int jj = blockIdx.y;
	int kk_local = blockIdx.z * blockDim.x + threadIdx.x;
	int kk = kk_start + kk_local;
	int file_idx;
	int file_f;

	if (stage < 0 || stage >= numharmstages || batch_per_file <= 0 ||
		f >= total_fundamental_num)
		return;

	file_idx = f / batch_per_file;
	file_f = f - file_idx * batch_per_file;
	if (kk_local < kk_count && kk < fundamental_numrs &&
		too_large[file_idx] == 0)
	{
		int fundamental_plane_offset =
			(ii * fundamental_numzs + jj) * fundamental_numrs;
		int fundamental_index = fundamental_plane_offset + kk;
		const float *fundamental_base =
			fundamental_powers_flat +
			(long long)f * fundamental_size + fundamental_plane_offset;
		float power = __ldg(&fundamental_base[kk]);
		SearchValue *file_results =
			search_results + (long long)file_idx * max_searchnum;
		unsigned long long int *file_count = search_nums + file_idx;
		int *file_too_large = too_large + file_idx;
		long long hit_index =
			pre_size +
			(long long)file_f * (long long)numharmstages *
				fundamental_size +
			(long long)stage * fundamental_size +
			(long long)fundamental_index;

		(void)emit_search_hit_cu(power > powcuts_device[stage], hit_index,
								 power, file_results, file_count,
								 max_searchnum, file_too_large);
	}
}

extern "C" void search_accumulated_stage_many(ffdotpows_cu *fundamentals,
											  int stage,
											  int numharmstages,
											  int batch_per_file,
											  int file_count,
											  cudaStream_t stream,
											  SearchValue *search_results,
											  unsigned long long int *search_nums,
											  long long pre_size,
											  int proper_batch_size,
											  int max_searchnum,
											  int *too_large,
											  int kk_start,
											  int kk_count)
{
	(void)proper_batch_size;
	if (fundamentals == NULL || batch_per_file <= 0 || file_count <= 0 ||
		kk_count <= 0 || stage < 0 || stage >= numharmstages)
		return;

	int threads = 128;
	ffdotpows_cu *fundamental = &fundamentals[0];
	int total_fundamental_num = batch_per_file * file_count;
	dim3 gridDim(fundamental->numws * total_fundamental_num,
				 fundamental->numzs,
				 (kk_count + threads - 1) / threads);
	long long fundamental_size =
		(long long)fundamental->numws *
		(long long)fundamental->numzs *
		(long long)fundamental->numrs;

	accel_nvtx_push("search_accumulated_stage_many");
	search_accumulated_stage_many_kernel<<<gridDim, threads, 0, stream>>>(
		fundamental->numrs,
		fundamental->numzs,
		fundamental->numws,
		fundamental->powers,
		stage,
		numharmstages,
		total_fundamental_num,
		batch_per_file,
		fundamental_size,
		search_results,
		search_nums,
		pre_size,
		max_searchnum,
		too_large,
		kk_start,
		kk_count);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
}

__global__ void after_fft_grouped_accumulate_all_tasks_many_kernel(
	const AccelFftAccumulateTask *__restrict__ tasks,
	int task_count,
	float *__restrict__ fundamental_powers,
	const fcomplex *__restrict__ full_tmp_array,
	int fundamental_numws,
	int fundamental_numzs,
	int fundamental_numrs,
	long long fundamental_size,
	int stage,
	int numharmstages,
	int total_batch,
	int batch_per_file,
	int file_count,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large)
{
	int b = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x - b * fundamental_numws;
	int jj = blockIdx.y;
	int kk = blockIdx.z * blockDim.x + threadIdx.x;

	__shared__ int s_active[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ int s_numrs[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ int s_fftlen[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ int s_offset[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ long long s_fft_start[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ float s_norm[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ const unsigned short *s_rinds[ACCEL_STAGE_GROUPED_MAX_TASKS];

	if (threadIdx.x < task_count && threadIdx.x < ACCEL_STAGE_GROUPED_MAX_TASKS)
	{
		int task_idx = threadIdx.x;
		AccelFftAccumulateTask task = tasks[task_idx];
		int active = 0;
		int fftlen = task.fftlen;
		int offset = task.binoffset * ACCEL_NUMBETWEEN;
		long long fft_start = 0;
		float norm = 0.0f;
		const unsigned short *rinds = NULL;
		int subw = subw_device[task.harm_slot_index * fundamental_numws + ii];
		int wind = (subw - task.wlo) / ACCEL_DW;
		int zind = __ldg(&task.zinds[jj]);

		if (b < task.batch_size && wind >= 0 && wind < task.ws_len &&
			zind >= 0 && zind < task.zs_len && fftlen > 0 &&
			offset >= 0 && offset < fftlen)
		{
			int local_fft = (b * task.ws_len + wind) * task.zs_len + zind;
			fft_start =
				task.fft_base + (long long)local_fft * (long long)fftlen;
			norm = 1.0f / ((float)fftlen * (float)fftlen);
			rinds = task.rinds + (long long)b * (long long)fundamental_numrs;
			active = 1;
		}
		s_active[task_idx] = active;
		s_numrs[task_idx] = task.numrs;
		s_fftlen[task_idx] = fftlen;
		s_offset[task_idx] = offset;
		s_fft_start[task_idx] = fft_start;
		s_norm[task_idx] = norm;
		s_rinds[task_idx] = rinds;
	}
	__syncthreads();

	if (kk >= fundamental_numrs || b >= total_batch)
		return;

	long long fundamental_plane_offset =
		((long long)ii * fundamental_numzs + jj) *
		(long long)fundamental_numrs;
	long long fundamental_index =
		(long long)b * fundamental_size + fundamental_plane_offset + kk;
	float acc = fundamental_powers[fundamental_index];

	for (int task_idx = 0; task_idx < task_count; task_idx++)
	{
		if (!s_active[task_idx])
			continue;

		int rind = __ldg(&s_rinds[task_idx][kk]);
		if (rind >= s_numrs[task_idx])
			continue;

		int fft_index = s_offset[task_idx] + rind;
		if (fft_index >= s_fftlen[task_idx])
			fft_index %= s_fftlen[task_idx];
		const fcomplex value =
			full_tmp_array[s_fft_start[task_idx] + fft_index];
		acc += (value.r * value.r + value.i * value.i) * s_norm[task_idx];
	}

	fundamental_powers[fundamental_index] = acc;

	if (batch_per_file <= 0)
		return;
	int file_idx = b / batch_per_file;
	if (file_idx < 0 || file_idx >= file_count)
		return;
	int file_f = b - file_idx * batch_per_file;
	if (too_large[file_idx] == 0)
	{
		long long hit_index =
			pre_size +
			(long long)file_f * (long long)numharmstages * fundamental_size +
			(long long)stage * fundamental_size + fundamental_plane_offset + kk;
		SearchValue *file_results =
			search_results + (long long)file_idx * (long long)max_searchnum;

		(void)emit_search_hit_cu(acc > powcuts_device[stage],
								 hit_index, acc, file_results,
								 search_nums + file_idx, max_searchnum,
								 too_large + file_idx);
	}
}

static void launch_after_fft_grouped_accumulate_stage_many(
	AccelFftAccumulateTask *tasks_dev,
	int task_count,
	float *fundamental_powers,
	fcomplex *tmp_array,
	int total_batch,
	int batch_per_file,
	int file_count,
	int fundamental_numws,
	int fundamental_numzs,
	int fundamental_numrs,
	long long fundamental_size,
	cudaStream_t stream,
	int stage,
	int numharmstages,
	SearchValue *search_results,
	unsigned long long int *search_nums,
	long long pre_size,
	int max_searchnum,
	int *too_large)
{
	if (task_count <= 0)
		return;
	if (task_count > ACCEL_STAGE_GROUPED_MAX_TASKS)
	{
		fprintf(stderr, "Grouped many accumulator stage task count exceeds shared metadata capacity: %d\n",
				task_count);
		exit(EXIT_FAILURE);
	}
	const int threads_after = 256;
	dim3 blocks_after(fundamental_numws * total_batch, fundamental_numzs,
					  (fundamental_numrs + threads_after - 1) /
						  threads_after);

	accel_nvtx_push("after_fft_grouped_accumulate_all_tasks_many_kernel");
	after_fft_grouped_accumulate_all_tasks_many_kernel
		<<<blocks_after, threads_after, 0, stream>>>(
			tasks_dev, task_count, fundamental_powers, tmp_array,
			fundamental_numws, fundamental_numzs, fundamental_numrs,
			fundamental_size, stage, numharmstages, total_batch,
			batch_per_file, file_count, search_results, search_nums,
			pre_size, max_searchnum, too_large);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
}

extern "C" void do_fft_grouped_accumulate_stage_many(
	AccelFftAccumulateTask *tasks_dev,
	int task_count,
	AccelFftPreTile *tiles_dev,
	int group_count,
	const int *group_fftlen,
	const long long *group_tmp_base_elems,
	const long long *group_total_ffts,
	const int *group_tile_start,
	const int *group_tile_count,
	int total_batch,
	int batch_per_file,
	int file_count,
	ffdotpows_cu *fundamental_array,
	fcomplex *tmp_array,
	cudaStream_t stream,
	cudaEvent_t pre_done_event,
	cudaEvent_t cufft_done_event,
	cudaEvent_t after_done_event,
	int stage,
	int numharmstages,
	SearchValue *search_results,
	unsigned long long int *search_nums,
	long long pre_size,
	int max_searchnum,
	int *too_large)
{
	if (tasks_dev == NULL || task_count <= 0 || group_count <= 0 ||
		tiles_dev == NULL || fundamental_array == NULL || tmp_array == NULL)
		return;
	if (group_fftlen == NULL || group_tmp_base_elems == NULL ||
		group_total_ffts == NULL || group_tile_start == NULL ||
		group_tile_count == NULL)
	{
		fprintf(stderr, "Invalid grouped many accumulator execution metadata\n");
		exit(EXIT_FAILURE);
	}

	int fundamental_numws = fundamental_array[0].numws;
	int fundamental_numzs = fundamental_array[0].numzs;
	int fundamental_numrs = fundamental_array[0].numrs;
	if (total_batch <= 0 || batch_per_file <= 0 || file_count <= 0 ||
		fundamental_numws <= 0 || fundamental_numzs <= 0 ||
		fundamental_numrs <= 0 || fundamental_array[0].powers == NULL)
	{
		fprintf(stderr, "Invalid grouped many accumulator fundamental descriptor\n");
		exit(EXIT_FAILURE);
	}
	if (stage < 0 || stage >= numharmstages || search_results == NULL ||
		search_nums == NULL || too_large == NULL)
	{
		fprintf(stderr, "Invalid grouped many accumulator fused-search metadata\n");
		exit(EXIT_FAILURE);
	}
	long long fundamental_size =
		(long long)fundamental_numws *
		(long long)fundamental_numzs *
		(long long)fundamental_numrs;

	accel_nvtx_push("do_fft_grouped_accumulate_stage_many");
	for (int group_idx = 0; group_idx < group_count; group_idx++)
	{
		launch_pre_fft_grouped_accumulate_group(
			tasks_dev,
			tiles_dev + group_tile_start[group_idx],
			group_tile_count[group_idx],
			group_fftlen[group_idx],
			tmp_array,
			stream);
	}
	if (pre_done_event != NULL)
		CUDA_CHECK(cudaEventRecord(pre_done_event, stream));

	for (int group_idx = 0; group_idx < group_count; group_idx++)
	{
		run_cufft_grouped_accumulate_group(
			"many",
			stage,
			group_idx,
			group_count,
			group_fftlen[group_idx],
			tmp_array + group_tmp_base_elems[group_idx],
			group_total_ffts[group_idx],
			group_tmp_base_elems[group_idx],
			group_tile_count[group_idx],
			stream);
	}
	if (cufft_done_event != NULL)
		CUDA_CHECK(cudaEventRecord(cufft_done_event, stream));

	launch_after_fft_grouped_accumulate_stage_many(
		tasks_dev,
		task_count,
		fundamental_array[0].powers,
		tmp_array,
		total_batch,
		batch_per_file,
		file_count,
		fundamental_numws,
		fundamental_numzs,
		fundamental_numrs,
		fundamental_size,
		stream,
		stage,
		numharmstages,
		search_results,
		search_nums,
		pre_size,
		max_searchnum,
		too_large);
	if (after_done_event != NULL)
		CUDA_CHECK(cudaEventRecord(after_done_event, stream));
	accel_nvtx_pop();
}

	__global__ void pre_fft_grouped_segmented_kernel(
		const AccelFftGroupTask *__restrict__ tasks,
		int task_count,
		fcomplex *__restrict__ full_tmpdat_array,
	int fftlen,
	int max_task_ffts)
{
	int task_idx = blockIdx.z;
	int local_fft = (int)blockIdx.y;
	int kk = (int)blockIdx.x * blockDim.x + threadIdx.x;
	int half_fftlen = fftlen / 2;

	if (task_idx >= task_count || local_fft >= max_task_ffts ||
		kk >= half_fftlen || half_fftlen <= 0)
		return;

	AccelFftGroupTask task = tasks[task_idx];
	int task_ffts = task.batch_size * task.ws_len * task.zs_len;
	int b;
	int ii;
	int jj;

	if (local_fft >= task_ffts)
		return;

	decode_group_local_fft(local_fft, task.ws_len, task.zs_len, &b, &ii, &jj);
	long long fft_offset = (task.fft_base + local_fft) * (long long)fftlen;
	long long kern_offset =
		((long long)ii * (long long)task.zs_len + (long long)jj) *
		(long long)fftlen;

	float4 *pdata = (float4 *)(&task.pdata[b * fftlen]);
	float4 *fdata = (float4 *)(&full_tmpdat_array[fft_offset]);
	float4 *fkern = (float4 *)(&task.fkern[kern_offset]);

	float4 p = pdata[kk];
	float4 k = fkern[kk];

	float2 p1 = make_float2(p.x, p.y);
	float2 k1 = make_float2(k.x, k.y);
	float2 p2 = make_float2(p.z, p.w);
	float2 k2 = make_float2(k.z, k.w);

	float2 res1 = make_float2(p1.x * k1.x + p1.y * k1.y,
							   p1.y * k1.x - p1.x * k1.y);
	float2 res2 = make_float2(p2.x * k2.x + p2.y * k2.y,
							   p2.y * k2.x - p2.x * k2.y);

	fdata[kk] = make_float4(res1.x, res1.y, res2.x, res2.y);
}

__global__ void after_fft_grouped_segmented_kernel(
	const AccelFftGroupTask *__restrict__ tasks,
	int task_count,
	const fcomplex *__restrict__ full_tmp_array,
	int fftlen,
	int max_task_ffts,
	int max_task_output_pairs)
{
	int task_idx = blockIdx.z;
	int local_fft = (int)blockIdx.y;
	int pair_idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
	int kk0 = pair_idx * 2;

	if (task_idx >= task_count || local_fft >= max_task_ffts ||
		pair_idx >= max_task_output_pairs)
		return;

	AccelFftGroupTask task = tasks[task_idx];
	int task_ffts = task.batch_size * task.ws_len * task.zs_len;
	int task_output_pairs = (task.max_rs_len + 1) / 2;
	int b;
	int ii;
	int jj;

	if (local_fft >= task_ffts || pair_idx >= task_output_pairs)
		return;

	decode_group_local_fft(local_fft, task.ws_len, task.zs_len, &b, &ii, &jj);
	long long fft_offset = (task.fft_base + local_fft) * (long long)fftlen;
	const fcomplex *output =
		&full_tmp_array[fft_offset + task.binoffset * ACCEL_NUMBETWEEN];
	int index0 = b * task.plane_stride +
				 ((ii * task.zs_len + jj) * task.max_rs_len) + kk0;
	float norm = 1.0f / ((float)task.fftlen * (float)task.fftlen);

	if (kk0 + 1 < task.max_rs_len)
	{
		float4 v = ((const float4 *)output)[pair_idx];
		task.powers[index0] = (v.x * v.x + v.y * v.y) * norm;
		task.powers[index0 + 1] = (v.z * v.z + v.w * v.w) * norm;
	}
	else if (kk0 < task.max_rs_len)
	{
		fcomplex value = output[kk0];
		task.powers[index0] =
			(value.r * value.r + value.i * value.i) * norm;
	}
}

template <int PRE_BK, int PRE_ZT>
__global__ void pre_fft_grouped_accumulate_tiled_kernel(
	const AccelFftAccumulateTask *__restrict__ tasks,
	int task_count,
	fcomplex *__restrict__ full_tmpdat_array,
	int fftlen,
	int max_task_tiles)
{
	__shared__ AccelFftAccumulateTask s_task;
	__shared__ float4 s_pdata[PRE_BK];

	int task_idx = blockIdx.z;
	int tile_idx = (int)blockIdx.y;
	int tx = threadIdx.x;
	int z_lane = threadIdx.y;
	int half_fftlen = fftlen >> 1;

	if (task_idx >= task_count || tile_idx >= max_task_tiles ||
		half_fftlen <= 0)
		return;

	if (tx == 0 && z_lane == 0)
		s_task = tasks[task_idx];
	__syncthreads();

	AccelFftAccumulateTask task = s_task;
	int ztile_count = (task.zs_len + PRE_ZT - 1) / PRE_ZT;
	if (ztile_count <= 0)
		return;

	int kk = (int)blockIdx.x * PRE_BK + tx;
	int tmp = tile_idx;
	int ztile = tmp % ztile_count;
	tmp /= ztile_count;
	int ii = tmp % task.ws_len;
	int b = tmp / task.ws_len;
	int jj = ztile * PRE_ZT + z_lane;
	int task_tiles = task.batch_size * task.ws_len * ztile_count;
	bool tile_valid =
		tile_idx < task_tiles && b < task.batch_size && jj < task.zs_len;
	bool k_valid = kk < half_fftlen;
	bool active = tile_valid && k_valid;

	if (z_lane == 0 && tile_valid && k_valid)
	{
		const float4 *pdata =
			(const float4 *)(&task.pdata[(long long)b * (long long)fftlen]);
		s_pdata[tx] = pdata[kk];
	}
	__syncthreads();

	if (!active)
		return;

	int local_fft = (b * task.ws_len + ii) * task.zs_len + jj;
	long long fft_offset =
		task.fft_base + (long long)local_fft * (long long)fftlen;
	long long kern_offset =
		((long long)ii * (long long)task.zs_len + (long long)jj) *
		(long long)fftlen;

	float4 *fdata = (float4 *)(&full_tmpdat_array[fft_offset]);
	const float4 *fkern = (const float4 *)(&task.fkern[kern_offset]);
	float4 p = s_pdata[tx];
	float4 k = fkern[kk];

	float2 p1 = make_float2(p.x, p.y);
	float2 k1 = make_float2(k.x, k.y);
	float2 p2 = make_float2(p.z, p.w);
	float2 k2 = make_float2(k.z, k.w);

	float2 res1 = make_float2(p1.x * k1.x + p1.y * k1.y,
							   p1.y * k1.x - p1.x * k1.y);
	float2 res2 = make_float2(p2.x * k2.x + p2.y * k2.y,
							   p2.y * k2.x - p2.x * k2.y);

	fdata[kk] = make_float4(res1.x, res1.y, res2.x, res2.y);
}

template <int PRE_BK, int PRE_ZT, int PRE_BT>
__global__ void pre_fft_grouped_accumulate_compact_kernel(
	const AccelFftAccumulateTask *__restrict__ tasks,
	const AccelFftPreTile *__restrict__ tiles,
	int tile_count,
	fcomplex *__restrict__ full_tmpdat_array,
	int fftlen, bool tile_first)
{
	__shared__ AccelFftAccumulateTask s_task;
	__shared__ AccelFftPreTile s_tile;
	__shared__ float4 s_pdata[PRE_BT][PRE_BK];

	int tile_idx = tile_first ? (int)blockIdx.x :
		(int)blockIdx.y + (int)blockIdx.z * (int)gridDim.y;
	int tx = threadIdx.x;
	int z_lane = threadIdx.y;
	int half_fftlen = fftlen >> 1;

	if (tile_idx >= tile_count || half_fftlen <= 0)
		return;

	if (tx == 0 && z_lane == 0)
	{
		s_tile = tiles[tile_idx];
		s_task = tasks[s_tile.task_idx];
	}
	__syncthreads();

	AccelFftPreTile tile = s_tile;
	AccelFftAccumulateTask task = s_task;
	int k_block = tile_first ? (int)blockIdx.y : (int)blockIdx.x;
	int kk = k_block * PRE_BK + tx;
	int jj = tile.ztile * PRE_ZT + z_lane;
	bool k_valid = kk < half_fftlen;
	bool z_valid = jj < task.zs_len;

	if (z_lane == 0 && k_valid)
	{
		for (int bt = 0; bt < PRE_BT; bt++)
		{
			int b = tile.b + bt;
			if (b < task.batch_size)
			{
				const float4 *pdata =
					(const float4 *)(&task.pdata[(long long)b *
												 (long long)fftlen]);
				s_pdata[bt][tx] = pdata[kk];
			}
		}
	}
	__syncthreads();

	if (!k_valid || !z_valid)
		return;

	long long kern_offset =
		((long long)tile.w * (long long)task.zs_len + (long long)jj) *
		(long long)fftlen;

	const float4 *fkern = (const float4 *)(&task.fkern[kern_offset]);
	float4 k = fkern[kk];
	float2 k1 = make_float2(k.x, k.y);
	float2 k2 = make_float2(k.z, k.w);

	for (int bt = 0; bt < PRE_BT; bt++)
	{
		int b = tile.b + bt;
		if (b >= task.batch_size)
			continue;

		int local_fft =
			(b * task.ws_len + tile.w) * task.zs_len + jj;
		long long fft_offset =
			task.fft_base + (long long)local_fft * (long long)fftlen;
		float4 *fdata = (float4 *)(&full_tmpdat_array[fft_offset]);
		float4 p = s_pdata[bt][tx];
		float2 p1 = make_float2(p.x, p.y);
		float2 p2 = make_float2(p.z, p.w);

		float2 res1 = make_float2(p1.x * k1.x + p1.y * k1.y,
								   p1.y * k1.x - p1.x * k1.y);
		float2 res2 = make_float2(p2.x * k2.x + p2.y * k2.y,
								   p2.y * k2.x - p2.x * k2.y);

		fdata[kk] = make_float4(res1.x, res1.y, res2.x, res2.y);
	}
}

template <bool EMIT_SEARCH>
__global__ void after_fft_grouped_accumulate_stage_kernel(
	const AccelFftAccumulateTask *__restrict__ tasks,
	int task_count,
	float *__restrict__ fundamental_powers,
	const fcomplex *__restrict__ full_tmp_array,
	int fundamental_numws,
	int fundamental_numzs,
	int fundamental_numrs,
	long long fundamental_size,
	int stage,
	int numharmstages,
	int fundamental_num,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large)
{
	int b = blockIdx.x / fundamental_numws;
	int ii = blockIdx.x - b * fundamental_numws;
	int jj = blockIdx.y;
	int kk = blockIdx.z * blockDim.x + threadIdx.x;

	__shared__ int s_active[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ int s_numrs[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ long long s_value_base[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ float s_norm[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ const unsigned short *s_rinds[ACCEL_STAGE_GROUPED_MAX_TASKS];

	if (threadIdx.x < task_count && threadIdx.x < ACCEL_STAGE_GROUPED_MAX_TASKS)
	{
		int task_idx = threadIdx.x;
		AccelFftAccumulateTask task = tasks[task_idx];
		int active = 0;
		long long value_base = 0;
		float norm = 0.0f;
		const unsigned short *rinds = NULL;
		int subw = subw_device[task.harm_slot_index * fundamental_numws + ii];
		int wind = (subw - task.wlo) / ACCEL_DW;
		int zind = __ldg(&task.zinds[jj]);

		if (b < task.batch_size && wind >= 0 && wind < task.ws_len &&
			zind >= 0 && zind < task.zs_len)
		{
			int local_fft = (b * task.ws_len + wind) * task.zs_len + zind;
			int offset = task.binoffset * ACCEL_NUMBETWEEN;
			value_base =
				task.fft_base +
				(long long)local_fft * (long long)task.fftlen + offset;
			norm = 1.0f / ((float)task.fftlen * (float)task.fftlen);
			rinds = task.rinds + (long long)b * (long long)fundamental_numrs;
			active = 1;
		}
		s_active[task_idx] = active;
		s_numrs[task_idx] = task.numrs;
		s_value_base[task_idx] = value_base;
		s_norm[task_idx] = norm;
		s_rinds[task_idx] = rinds;
	}
	__syncthreads();

	if (kk >= fundamental_numrs)
		return;

	float power_sum = 0.0f;
	for (int task_idx = 0; task_idx < task_count; task_idx++)
	{
		if (!s_active[task_idx])
			continue;

		int rind = __ldg(&s_rinds[task_idx][kk]);
		if (rind < 0 || rind >= s_numrs[task_idx])
			continue;

		const fcomplex value = full_tmp_array[s_value_base[task_idx] + rind];
		power_sum +=
			(value.r * value.r + value.i * value.i) * s_norm[task_idx];
	}

	long long fundamental_plane_offset =
		((long long)ii * fundamental_numzs + jj) *
		(long long)fundamental_numrs;
	long long fundamental_index =
		(long long)b * fundamental_size +
		fundamental_plane_offset + kk;
	float new_power = fundamental_powers[fundamental_index] + power_sum;
	fundamental_powers[fundamental_index] = new_power;

	if (EMIT_SEARCH && b < fundamental_num && *too_large == 0)
	{
		long long in_batch_index = fundamental_plane_offset + kk;
		long long hit_index =
			pre_size +
			(long long)b * (long long)numharmstages * fundamental_size +
			(long long)stage * fundamental_size + in_batch_index;

		(void)emit_search_hit_cu(new_power > powcuts_device[stage],
								 hit_index, new_power, search_results,
								 search_nums, max_searchnum, too_large);
	}
}

constexpr int ACCEL_GROUPED_R_PER_THREAD = 2;

#include "rind_rounding.cuh"

/* Pin the original kernel's observed y*y multiply, x*x FMA, and scaled
 * accumulation FMA. The compiler otherwise swaps the norm terms in the
 * two-task loop, changing the low bits even with unchanged source order. */
__device__ __forceinline__ float add_original_complex_power(float acc, float2 v, float norm)
{
    return __fmaf_rn(norm, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y)), acc);
}

template<int Z_ROWS, bool POWER_STORE = false, bool PAIR_READ = false, bool INTEGER_RIND = false>
__global__ void after_fft_grouped_accumulate_all_tasks_kernel(
	const AccelFftAccumulateTask *__restrict__ tasks,
	int task_count,
	float *__restrict__ fundamental_powers,
	const fcomplex *__restrict__ full_tmp_array,
	int fundamental_numws,
	int fundamental_numzs,
	int fundamental_numrs,
	long long fundamental_size,
	int first_stage, int stage,
	int numharmstages,
	int fundamental_num,
	SearchValue *__restrict__ search_results,
	unsigned long long int *__restrict__ search_nums,
	long long pre_size,
	int max_searchnum,
	int *__restrict__ too_large,
	bool r_first, bool slice_layout, int rind_phase, AccelPowerLayout power_layout)
{
	int plane = r_first ? blockIdx.z : blockIdx.x;
	int r_block = r_first ? blockIdx.x : blockIdx.z;
	int b = plane / fundamental_numws;
	int ii = plane - b * fundamental_numws;
	int first_z = blockIdx.y * Z_ROWS;
	int first_r = r_block * (blockDim.x * ACCEL_GROUPED_R_PER_THREAD) + threadIdx.x;

	__shared__ int s_numrs[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ const float2 *s_values[ACCEL_STAGE_GROUPED_MAX_TASKS][Z_ROWS];
	__shared__ float s_norm[ACCEL_STAGE_GROUPED_MAX_TASKS];
	__shared__ const unsigned short *s_rinds[ACCEL_STAGE_GROUPED_MAX_TASKS];
    __shared__ int s_rind_bias[ACCEL_STAGE_GROUPED_MAX_TASKS];
    __shared__ unsigned s_rind_meta[ACCEL_STAGE_GROUPED_MAX_TASKS];

	if (threadIdx.x < task_count && threadIdx.x < ACCEL_STAGE_GROUPED_MAX_TASKS)
	{
		int task_idx = threadIdx.x;
		AccelFftAccumulateTask task = tasks[task_idx];
		const int subw = subw_device[task.harm_slot_index * fundamental_numws + ii];
		const int wind = (subw - task.wlo) / ACCEL_DW;
		const bool active = b < task.batch_size && wind >= 0 && wind < task.ws_len;
		s_numrs[task_idx] = active ? task.numrs : 0;
		const int power_id = power_group_index(task.fftlen);
        /* Keep group metadata in kernel parameters instead of materializing
         * the dynamically indexed array in per-thread local memory. */
        AccelPowerGroup pg{};
        if (POWER_STORE) {
            if (power_id == 0) pg = power_layout.group[0];
            else if (power_id == 1) pg = power_layout.group[1];
            else if (power_id == 2) pg = power_layout.group[2];
        }
        const bool is_power = pg.powers != nullptr;
        s_norm[task_idx] = is_power ? 0.0f : 1.0f / ((float)task.fftlen * (float)task.fftlen);
		s_rinds[task_idx] = active ? task.rinds + (long long)b * fundamental_numrs : NULL;
        if (INTEGER_RIND) {
            /* Task slots are 0, 1..2, 3..6, 7..14, 15..30. Dropping
             * multiples of 256 from 4*fullrlo changes the rounded value
             * by a multiple of eight bins, preserving tie parity and rlo. */
            const unsigned slot = task.harm_slot_index + 1;
            const int shift = 32 - __clz(slot);
            const int num = 2 * (slot - (1u << (shift - 1))) + 1;
            const int phase = (rind_phase + b * fundamental_numrs) & 255;
            s_rind_bias[task_idx] = dyadic_rind_bias(phase, num, shift);
            s_rind_meta[task_idx] = (num << 8) | shift;
        }
		#pragma unroll
		for (int z = 0; z < Z_ROWS; z++)
		{
			const int jj = first_z + z;
			const int zind = jj < fundamental_numzs ? __ldg(&task.zinds[jj]) : task.zs_len;
			// Only a group actually executed by the template-major callback is transposed.
			long long row = ((long long)b * task.ws_len + wind) * task.zs_len + zind;
            if ((is_power && pg.template_major) || (!is_power && slice_layout && task.fftlen == 4096))
                row = ((long long)wind * task.zs_len + zind) * task.batch_size + b;
			s_values[task_idx][z] = nullptr;
            if (active && zind < task.zs_len) {
                if (is_power) {
                    const long long transform = (task.fft_base - pg.fft_base) / task.fftlen + row;
                    s_values[task_idx][z] = reinterpret_cast<const float2 *>(pg.powers + transform * pg.stride);
                } else {
                    s_values[task_idx][z] = reinterpret_cast<const float2 *>(full_tmp_array) + task.fft_base +
                        row * task.fftlen + (long long)task.binoffset * ACCEL_NUMBETWEEN;
                }
            }
		}
	}
	__syncthreads();

	if (b >= fundamental_num)
		return;

	long long fundamental_plane_offset =
		((long long)ii * fundamental_numzs + first_z) *
		(long long)fundamental_numrs;
	const long long row_base =
		(long long)b * fundamental_size + fundamental_plane_offset;
	const bool more_stages = stage + 1 < numharmstages;

	// The r-index lookup is identical for adjacent z planes. Reuse it
	// while summing the same subharmonics in their original order.
	float powers[Z_ROWS][ACCEL_GROUPED_R_PER_THREAD];
	#pragma unroll
	for (int z = 0; z < Z_ROWS; z++)
	{
		#pragma unroll
		for (int part = 0; part < ACCEL_GROUPED_R_PER_THREAD; part++)
		{
			const int kk = first_r + part * blockDim.x;
			powers[z][part] = first_z + z < fundamental_numzs && kk < fundamental_numrs
				? fundamental_powers[row_base + (long long)z * fundamental_numrs + kk] : 0.0f;
		}
	}
    /* Preserve each intermediate search and the original FP32 addition
     * order while keeping fundamental powers in registers across stages.
     * Only the final stage of this pass writes the accumulated plane. */
    int first_task = 0;
    for (int pass_stage = first_stage; pass_stage <= stage; pass_stage++)
    {
        const int end_task = first_stage == stage ? task_count :
            first_task + (1 << (pass_stage - 1));
        const float power_cut = powcuts_device[pass_stage];
        /* Read two independent harmonic rows before updating the same
         * accumulator. Never reassociate their FP32 additions. */
        if (PAIR_READ)
        {
            for (int t = first_task; t < end_task; t += 2)
            {
                const int n0 = s_numrs[t];
                const int n1 = t + 1 < end_task ? s_numrs[t + 1] : 0;
                const float norm0 = s_norm[t], norm1 = t + 1 < end_task ? s_norm[t + 1] : 0.0f;
                #pragma unroll
                for (int part = 0; part < ACCEL_GROUPED_R_PER_THREAD; part++)
                {
                    const int kk = first_r + part * blockDim.x;
                    if (kk >= fundamental_numrs)
                        break;
                    const int r0 = n0 > 0 ? __ldg(s_rinds[t] + kk) : n0;
                    const int r1 = n1 > 0 ? __ldg(s_rinds[t + 1] + kk) : n1;
                    #pragma unroll
                    for (int z = 0; z < Z_ROWS; z++)
                    {
                        const float2 *p0 = r0 < n0 ? s_values[t][z] : NULL;
                        const float2 *p1 = r1 < n1 ? s_values[t + 1][z] : NULL;
                        float2 v0, v1;
                        if (p0)
                            v0 = __ldg(p0 + r0);
                        if (p1)
                            v1 = __ldg(p1 + r1);
                        if (p0)
                            powers[z][part] = add_original_complex_power(powers[z][part], v0, norm0);
                        if (p1)
                            powers[z][part] = add_original_complex_power(powers[z][part], v1, norm1);
                    }
                }
            }
        }
        else
    	for (int task_idx = first_task; task_idx < end_task; task_idx++)
    	{
    		const int numrs = s_numrs[task_idx];
    		if (numrs <= 0)
    			continue;
    		const unsigned short *rinds = s_rinds[task_idx];
    		const float norm = s_norm[task_idx];
    		#pragma unroll
    		for (int part = 0; part < ACCEL_GROUPED_R_PER_THREAD; part++)
    		{
    			const int kk = first_r + part * blockDim.x;
    			if (kk >= fundamental_numrs)
    				break;
    			const int rind = INTEGER_RIND ?
                round_dyadic_even(s_rind_bias[task_idx] + kk * (int)(s_rind_meta[task_idx] >> 8),
                                  s_rind_meta[task_idx] & 255) :
                __ldg(rinds + kk);
    			if (rind >= numrs)
    				continue;
    			#pragma unroll
    			for (int z = 0; z < Z_ROWS; z++)
    			{
    				const float2 *values = s_values[task_idx][z];
    				if (values != NULL)
    				{
                    if (POWER_STORE && norm == 0.0f)
                        powers[z][part] += __ldg(reinterpret_cast<const float *>(values) + rind);
                    else {
                        const float2 value = __ldg(values + rind);
                        if (INTEGER_RIND)
                            powers[z][part] = add_original_complex_power(powers[z][part], value, norm);
                        else
                            powers[z][part] += (value.x * value.x + value.y * value.y) * norm;
                    }
    				}
    			}
    		}
    	}
    	#pragma unroll
    	for (int z = 0; z < Z_ROWS; z++)
    	{
    		if (first_z + z >= fundamental_numzs)
    			break;
    		#pragma unroll
    		for (int part = 0; part < ACCEL_GROUPED_R_PER_THREAD; part++)
    		{
    			const int kk = first_r + part * blockDim.x;
    			if (kk >= fundamental_numrs)
    				break;
    			const long long offset = (long long)z * fundamental_numrs + kk;
    			const float acc = powers[z][part];
    			if (pass_stage == stage && more_stages)
    				fundamental_powers[row_base + offset] = acc;
    			if (acc > power_cut && *too_large == 0)
    			{
    				const long long hit_index = pre_size +
    					(long long)b * numharmstages * fundamental_size +
    					(long long)pass_stage * fundamental_size + fundamental_plane_offset + offset;
    				(void)emit_search_hit_cu(true, hit_index, acc, search_results,
    				                         search_nums, max_searchnum, too_large);
    			}
    		}
    	}
        first_task = end_task;
    }
}

// Define a comparison function object for comparing the index fields of two SearchValue structures
struct CompareSearchValue
{
	__host__ __device__ bool operator()(const SearchValue &a, const SearchValue &b) const
	{
		return a.index < b.index;
	}
};

void sort_search_results(SearchValue *search_results, unsigned long long int search_num)
{
	// Wrap the raw pointer with thrust::device_ptr so that it can be used in thrust algorithms
	thrust::device_ptr<SearchValue> dev_ptr(search_results);

	// Use thrust sorting with the custom comparator
	thrust::sort(thrust::device, dev_ptr, dev_ptr + search_num, CompareSearchValue());
}

// -----------------------------------------------------------------------------
// Experimental fused FFT backend:
// pdata * conj(fkern) -> shared-memory radix-2 IFFT -> power
//
// Only supports:
//   fftlen = 128 / 256 / 512 / 1024 / 2048
//   padded_powers path
//
// It bypasses:
//   pre_fft_kernel
//   cufftExecC2C
//   after_fft_kernel
// Experiments show it slower than former code, so do not use it for now.
// -----------------------------------------------------------------------------

// __device__ __forceinline__ int bit_reverse_nbits(int x, int bits)
// {
//     int y = 0;
// #pragma unroll
//     for (int i = 0; i < 16; i++) {
//         if (i < bits) {
//             y = (y << 1) | (x & 1);
//             x >>= 1;
//         }
//     }
//     return y;
// }

// __device__ __forceinline__ float2 cadd_f2(float2 a, float2 b)
// {
//     return make_float2(a.x + b.x, a.y + b.y);
// }

// __device__ __forceinline__ float2 csub_f2(float2 a, float2 b)
// {
//     return make_float2(a.x - b.x, a.y - b.y);
// }

// __device__ __forceinline__ float2 cmul_f2(float2 a, float2 b)
// {
//     return make_float2(a.x * b.x - a.y * b.y,
//                        a.x * b.y + a.y * b.x);
// }

// template<int FFTLEN, int LOGN>
// __global__ void fused_pre_ifft_power_radix2_kernel(
//     const fcomplex *__restrict__ pdata_array,
//     const fcomplex *__restrict__ fkern_gpu,
//     float *__restrict__ powers,
//     int batch_size,
//     int ws_len,
//     int zs_len,
//     int offset,
//     float norm,
//     int max_rs_len,
//     int plane_stride)
// {
//     extern __shared__ float2 s[];

//     const int tid = threadIdx.x;
//     const int local_fft = blockIdx.x;

//     const int plane_per_batch = ws_len * zs_len;

//     const int b = local_fft / plane_per_batch;
//     const int plane = local_fft - b * plane_per_batch;
//     const int ii = plane / zs_len;
//     const int jj = plane - ii * zs_len;

//     if (b >= batch_size || ii >= ws_len || jj >= zs_len)
//         return;

//     const long long pdata_base =
//         (long long)b * (long long)FFTLEN;

//     const long long kern_base =
//         ((long long)ii * (long long)zs_len + (long long)jj) *
//         (long long)FFTLEN;

//     const int i0 = tid;
//     const int i1 = tid + FFTLEN / 2;

//     // Load two complex values per thread.
//     // Input is bit-reversal permuted for iterative DIT IFFT.
//     if (i0 < FFTLEN) {
//         const fcomplex p = pdata_array[pdata_base + i0];
//         const fcomplex k = fkern_gpu[kern_base + i0];

//         // Original pre_fft formula: p * conj(k)
//         const float real = p.r * k.r + p.i * k.i;
//         const float imag = p.i * k.r - p.r * k.i;

//         const int r = bit_reverse_nbits(i0, LOGN);
//         s[r] = make_float2(real, imag);
//     }

//     if (i1 < FFTLEN) {
//         const fcomplex p = pdata_array[pdata_base + i1];
//         const fcomplex k = fkern_gpu[kern_base + i1];

//         const float real = p.r * k.r + p.i * k.i;
//         const float imag = p.i * k.r - p.r * k.i;

//         const int r = bit_reverse_nbits(i1, LOGN);
//         s[r] = make_float2(real, imag);
//     }

//     __syncthreads();

//     // Unnormalized inverse FFT.
//     // cuFFT inverse uses positive sign and no 1/N scaling.
//     for (int m = 2; m <= FFTLEN; m <<= 1) {
//         const int mh = m >> 1;

//         const int butterfly = tid;
//         const int group = butterfly / mh;
//         const int j = butterfly - group * mh;

//         const int idx0 = group * m + j;
//         const int idx1 = idx0 + mh;

//         const float angle = 2.0f * CUDART_PI_F * (float)j / (float)m;

//         float sn, cs;
//         __sincosf(angle, &sn, &cs);

//         const float2 w = make_float2(cs, sn);

//         const float2 a = s[idx0];
//         const float2 bval = s[idx1];
//         const float2 t = cmul_f2(bval, w);

//         s[idx0] = cadd_f2(a, t);
//         s[idx1] = csub_f2(a, t);

//         __syncthreads();
//     }

//     const int out_base =
//         b * plane_stride +
//         ((ii * zs_len + jj) * max_rs_len);

//     const int k0 = tid;
//     const int k1 = tid + FFTLEN / 2;

//     if (k0 < max_rs_len) {
//         const int src = offset + k0;
//         if (src < FFTLEN) {
//             const float2 v = s[src];
//             powers[out_base + k0] = (v.x * v.x + v.y * v.y) * norm;
//         }
//     }

//     if (k1 < max_rs_len) {
//         const int src = offset + k1;
//         if (src < FFTLEN) {
//             const float2 v = s[src];
//             powers[out_base + k1] = (v.x * v.x + v.y * v.y) * norm;
//         }
//     }
// }

// static inline int accel_fft_radix2_fused_supported(int fftlen)
// {
//     return fftlen == 128 || fftlen == 256 || fftlen == 512 ||
//            fftlen == 1024 || fftlen == 2048;
// }

// template<int FFTLEN, int LOGN>
// static inline void launch_fused_pre_ifft_power_radix2(
//     const fcomplex *pdata_array,
//     const fcomplex *fkern,
//     float *powers,
//     int batch_size,
//     int ws_len,
//     int zs_len,
//     int offset,
//     float norm,
//     int max_rs_len,
//     int plane_stride,
//     cudaStream_t stream)
// {
//     const int total_ffts = batch_size * ws_len * zs_len;
//     const int threads = FFTLEN / 2;
//     const size_t shmem = FFTLEN * sizeof(float2);

//     fused_pre_ifft_power_radix2_kernel<FFTLEN, LOGN>
//         <<<total_ffts, threads, shmem, stream>>>(
//             pdata_array,
//             fkern,
//             powers,
//             batch_size,
//             ws_len,
//             zs_len,
//             offset,
//             norm,
//             max_rs_len,
//             plane_stride
//         );
// }

// static inline int launch_fused_pre_ifft_power_radix2_dispatch(
//     int fftlen,
//     const fcomplex *pdata_array,
//     const fcomplex *fkern,
//     float *powers,
//     int batch_size,
//     int ws_len,
//     int zs_len,
//     int offset,
//     float norm,
//     int max_rs_len,
//     int plane_stride,
//     cudaStream_t stream)
// {
//     if (offset < 0 || max_rs_len <= 0 || offset + max_rs_len > fftlen)
//         return 0;

//     switch (fftlen) {
//     case 128:
//         launch_fused_pre_ifft_power_radix2<128, 7>(
//             pdata_array, fkern, powers,
//             batch_size, ws_len, zs_len,
//             offset, norm, max_rs_len, plane_stride, stream);
//         return 1;

//     case 256:
//         launch_fused_pre_ifft_power_radix2<256, 8>(
//             pdata_array, fkern, powers,
//             batch_size, ws_len, zs_len,
//             offset, norm, max_rs_len, plane_stride, stream);
//         return 1;

//     case 512:
//         launch_fused_pre_ifft_power_radix2<512, 9>(
//             pdata_array, fkern, powers,
//             batch_size, ws_len, zs_len,
//             offset, norm, max_rs_len, plane_stride, stream);
//         return 1;

//     case 1024:
//         launch_fused_pre_ifft_power_radix2<1024, 10>(
//             pdata_array, fkern, powers,
//             batch_size, ws_len, zs_len,
//             offset, norm, max_rs_len, plane_stride, stream);
//         return 1;

//     case 2048:
//         launch_fused_pre_ifft_power_radix2<2048, 11>(
//             pdata_array, fkern, powers,
//             batch_size, ws_len, zs_len,
//             offset, norm, max_rs_len, plane_stride, stream);
//         return 1;

//     default:
//         return 0;
//     }
// }

#if defined(ACCEL_HAVE_CUFFT_LOAD_CALLBACK) || defined(ACCEL_HAVE_CUFFTDX)
#include "fft_group_rows.cuh"
#endif
#ifdef ACCEL_HAVE_CUFFTDX
#include "fft_fused_dx.cuh"
#endif
#ifdef ACCEL_LEGACY_CUFFT_LOAD
extern "C" cufftResult attach_fundamental(cufftHandle plan, void *rows);

static __global__ void set_fundamental_params(AccelFundamentalRows *rows, AccelFundamentalRows values)
{
    *rows = values;
}
#endif

// Stage 0 keeps its normal threshold, raw-index packing and overflow replay.
// Its store callback only substitutes for the padded power-writing kernel.
extern "C" int try_fundamental_fft_callback(int fftlen, int binoffset, const ffdotpows_cu *fundamental,
                                            fcomplex *pdata, fcomplex *kernels, fcomplex *tmp, int batch,
                                            long long stride, cudaStream_t stream, int numharmstages, int allow_legacy)
{
#ifdef ACCEL_HAVE_CUFFTDX
    if (try_dx_fundamental(fftlen,binoffset,fundamental,pdata,kernels,batch,stride,stream))
        return 1;
#endif
#ifdef ACCEL_LEGACY_CUFFT_LOAD
    static const bool enabled = []() {
        const char *flag = getenv("ACCEL_STAGE0_CALLBACK");
        if (flag) return !strcmp(flag, "1");
        const char *group_flag = getenv("ACCEL_CUFFT_LOAD_CALLBACK");
        if (group_flag && !strcmp(group_flag, "0")) return false;
        const int sm = callback_device_sm();
        return sm == 75 || sm == 86;
    }();
    static bool unavailable = false;
    const int first = binoffset * ACCEL_NUMBETWEEN;
    if (!allow_legacy || numharmstages != 6 || !enabled || unavailable || fftlen != 4096 || fundamental->numws != 1 ||
        fundamental->numzs != 201 || !accel_fft_output_window_valid(fftlen, first, fundamental->numrs))
        return 0;

    CufftParams key = {};
    key.rank = 1;
    key.n[0] = key.idist = key.odist = fftlen;
    key.istride = key.ostride = 1;
    key.batch = fundamental->numzs * batch;
    key.load_callback = INT_MIN; // Separate from grouped layout keys, even for identical batch counts.
    cufftHandle plan = 0;
    size_t work_size;
    void *info = NULL;
    if (!find_in_cache(&key, &plan, &work_size, &info)) {
        cufftResult result = cufftCreate(&plan);
        if (result == CUFFT_SUCCESS)
            result = cufftSetAutoAllocation(plan, 0);
        if (result == CUFFT_SUCCESS && cudaMalloc(&info, sizeof(AccelFundamentalRows)) != cudaSuccess) {
            cudaGetLastError();
            result = CUFFT_ALLOC_FAILED;
        }
        if (result == CUFFT_SUCCESS)
            result = cufftMakePlan1d(plan, fftlen, CUFFT_C2C, key.batch, &work_size);
        if (result == CUFFT_SUCCESS)
            result = attach_fundamental(plan, info);
        if (result == CUFFT_SUCCESS)
            result = cufftGetSize(plan, &work_size);
        if (result != CUFFT_SUCCESS) {
            if (plan) cufftDestroy(plan);
            if (info) CUDA_CHECK(cudaFree(info));
            unavailable = true;
            fprintf(stderr, "Stage 0 cuFFT callbacks unavailable (%d); using explicit kernels\n", (int)result);
            return 0;
        }
        add_to_cache(&key, plan, work_size, info);
    }
    if (work_size) {
        ensure_cufft_shared_workspace(work_size);
        CHECK_CUFFT_ERRORS(cufftSetWorkArea(plan, g_cufft_shared_workspace));
    }
    CHECK_CUFFT_ERRORS(cufftSetStream(plan, stream));
    const AccelFundamentalRows rows = {pdata, kernels, fundamental->powers, stride,
                                       (unsigned)batch, first, fundamental->numrs};
    set_fundamental_params<<<1, 1, 0, stream>>>(static_cast<AccelFundamentalRows *>(info), rows);
    CUDA_CHECK(cudaGetLastError());
    CHECK_CUFFT_ERRORS(cufftExecC2C(plan, (cufftComplex *)tmp, (cufftComplex *)tmp, CUFFT_INVERSE));
    static bool reported = false;
    if (!reported) {
        fprintf(stderr, "[stage0_callback] fft=%d width=%d first=%d\n", fftlen, rows.width, first);
        reported = true;
    }
    return 1;
#else
    return 0;
#endif
}

void do_fft_batch(int fftlen, int binoffset, ffdotpows_cu *ffdot_array, subharminfo *shi, fcomplex *pdata_array, int *idx_array,
				  fcomplex *full_tmpdat_array, fcomplex *full_tmpout_array, int batch_size, fcomplex *fkern, cudaStream_t stream,
				  int padded_powers, long long plane_stride, int max_rs_len_hint)
{
	accel_nvtx_push("do_fft_batch_gpu");
	int ws_len_global = ffdot_array[0].numws;
	int zs_len_global = ffdot_array[0].numzs;
	int total_ffts = batch_size * ws_len_global * zs_len_global;
	// cufftHandle cu_plan;
	// CufftParams params = {};

	int max_rs_len = max_rs_len_hint;
	if (max_rs_len <= 0) {
		for (int b =0; b < batch_size; b++) {
			int rs_len = ffdot_array[b].numrs;
			if (rs_len > max_rs_len) {
				max_rs_len = rs_len;
			}
		}
	}
	const int offset = binoffset * ACCEL_NUMBETWEEN;
	const float norm = 1.0f / ((float)fftlen * (float)fftlen);
	int output_window_valid =
		accel_fft_output_window_valid(fftlen, offset, max_rs_len);
	if (fftlen <= 0 || offset < 0 || offset >= fftlen || max_rs_len <= 0) {
        fprintf(stderr,
                "Invalid FFT output offset/length (fftlen=%d offset=%d max_rs_len=%d)\n",
                fftlen, offset, max_rs_len);
        exit(EXIT_FAILURE);
    }

    // ---------------------------------------------------------------------
    // Existing cuFFT fallback path starts here.
    // Keep your original code below this point.
    // ---------------------------------------------------------------------
	constexpr int PRE_BK = 128;
	constexpr int PRE_ZT = 4;
	cufftHandle cu_plan = get_or_create_cufft_plan(fftlen, total_ffts, stream);

	// 2. run pre_fft_kernel
	dim3 threads_pre(PRE_BK, PRE_ZT, 1);
	int half_fftlen = fftlen / 2;
	int ktile_count = (half_fftlen + PRE_BK - 1) / PRE_BK;
	int ztile_count = (zs_len_global + PRE_ZT - 1) / PRE_ZT;
	dim3 blocks_pre(
		batch_size,
		ws_len_global,
		ztile_count * ktile_count
	);
	accel_nvtx_push("pre_fft_kernel");
	pre_fft_kernel_batch_float4<PRE_BK, PRE_ZT>
		<<<blocks_pre, threads_pre, 0, stream>>>(
			pdata_array,
			full_tmpdat_array,
			fkern,
			batch_size,
			ws_len_global,
			zs_len_global,
			fftlen
    );
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());

	// 3. run one batched inverse FFT over every (batch, w, z) plane
	accel_nvtx_push("cufft_inverse");
	CHECK_CUFFT_ERRORS(cufftExecC2C(cu_plan, (cufftComplex *)full_tmpdat_array,
								   (cufftComplex *)full_tmpdat_array,
								   CUFFT_INVERSE));
	accel_nvtx_pop();

	// 4. prepare to run after_fft_kernel
	// int max_rs_len = max_rs_len_hint;
	if (max_rs_len <= 0)
	{
		for (int b = 0; b < batch_size; b++)
		{
			ffdotpows_cu *ffdot = &ffdot_array[b];
			int rs_len = ffdot->numrs;
			if (rs_len > max_rs_len)
			{
				max_rs_len = rs_len;
			}
		}
	}

	// 5. run after_fft_kernel
	// const int offset = binoffset * ACCEL_NUMBETWEEN;
	// const float norm = 1.0 / (fftlen * fftlen);
	constexpr int AFTER_THREADS = 256;
	int threads_after = AFTER_THREADS;
	int max_pair_count = accel_fft_pair_count(max_rs_len);
	int use_fast_after =
		output_window_valid &&
		((offset & 1) == 0) &&
		((max_rs_len & 1) == 0) &&
		(!padded_powers || ((plane_stride & 1) == 0));

#ifdef DEBUG
	if (full_tmpout_array != NULL && full_tmpout_array != full_tmpdat_array)
	{
			fprintf(stderr,
					"Warning: distinct full_tmpout_array disables in-place FFT memory saving\n");
	}
#endif
	dim3 blocks_after_pair(ws_len_global * batch_size, zs_len_global,
						   (max_pair_count + threads_after - 1) /
							   threads_after);
	dim3 blocks_after_scalar(ws_len_global * batch_size, zs_len_global,
							 (max_rs_len + threads_after - 1) /
								 threads_after);

	if (padded_powers)
	{
		if (max_rs_len <= 0 || plane_stride <= 0)
		{
			fprintf(stderr,
					"Invalid padded FFT layout (max_rs_len=%d plane_stride=%lld)\n",
					max_rs_len, plane_stride);
				exit(EXIT_FAILURE);
			}
			accel_nvtx_push("do_fft_batch_gpu_padded_fast");
			if (use_fast_after)
			{
				accel_nvtx_push("after_fft_kernel_padded_fast");
				after_fft_kernel_batch_padded_fast<<<blocks_after_pair,
													 threads_after, 0,
													 stream>>>(
					ffdot_array[0].powers, full_tmpdat_array, offset, norm,
					ws_len_global, zs_len_global, fftlen, max_rs_len,
					plane_stride);
				accel_nvtx_pop();
			}
			else
			{
				accel_nvtx_push("after_fft_kernel_padded_wrap");
				after_fft_kernel_batch_padded_wrap<<<blocks_after_scalar,
													 threads_after, 0,
													 stream>>>(
					ffdot_array[0].powers, full_tmpdat_array, offset, norm,
					ws_len_global, zs_len_global, fftlen, max_rs_len,
					plane_stride);
				accel_nvtx_pop();
			}
			accel_nvtx_pop();
		}
		else
		{
		size_t layout_bytes = (size_t)batch_size * sizeof(int);
		int *idx_device = NULL;
		int *rs_len_device = NULL;
		AccelFftHostLayoutCopies *host_layout = NULL;

		if (idx_array == NULL)
		{
			fprintf(stderr, "Non-padded FFT path requires idx_array\n");
			exit(EXIT_FAILURE);
		}
		host_layout =
			(AccelFftHostLayoutCopies *)calloc(1, sizeof(*host_layout));
		if (host_layout == NULL)
		{
			fprintf(stderr, "Failed to allocate FFT layout host wrapper\n");
			exit(EXIT_FAILURE);
		}
		CUDA_CHECK(cudaMallocHost((void **)&host_layout->idx_host, layout_bytes));
		CUDA_CHECK(cudaMallocHost((void **)&host_layout->rs_len_host, layout_bytes));
		CUDA_CHECK(cudaMallocAsync((void **)&idx_device, layout_bytes, stream));
		CUDA_CHECK(cudaMallocAsync((void **)&rs_len_device, layout_bytes, stream));
		for (int b = 0; b < batch_size; b++)
		{
			host_layout->idx_host[b] = idx_array[b];
			host_layout->rs_len_host[b] = ffdot_array[b].numrs;
		}

		accel_nvtx_push("do_fft_batch_gpu_nonpadded");
		accel_nvtx_push("after_fft_layout_h2d");
		CUDA_CHECK(cudaMemcpyAsync(idx_device, host_layout->idx_host, layout_bytes,
								   cudaMemcpyHostToDevice, stream));
		CUDA_CHECK(cudaMemcpyAsync(rs_len_device, host_layout->rs_len_host,
								   layout_bytes, cudaMemcpyHostToDevice, stream));
			accel_nvtx_pop();
			accel_nvtx_push("after_fft_kernel");
			if (use_fast_after)
			{
				after_fft_kernel_batch<<<blocks_after_pair, threads_after, 0,
										 stream>>>(
					ffdot_array[0].powers, full_tmpdat_array, offset, norm,
					ws_len_global, zs_len_global, idx_device, rs_len_device,
					fftlen, max_rs_len);
			}
			else
			{
				after_fft_kernel_batch_wrap<<<blocks_after_scalar,
											  threads_after, 0, stream>>>(
					ffdot_array[0].powers, full_tmpdat_array, offset, norm,
					ws_len_global, zs_len_global, idx_device, rs_len_device,
					fftlen, max_rs_len);
			}
			accel_nvtx_pop();
			CUDA_CHECK(cudaFreeAsync(idx_device, stream));
		CUDA_CHECK(cudaFreeAsync(rs_len_device, stream));
		CUDA_CHECK(cudaLaunchHostFunc(stream, free_fft_host_layout_copies,
									  host_layout));
		accel_nvtx_pop();
	}
	CUDA_CHECK(cudaGetLastError());
	accel_nvtx_pop();
}

extern "C" void do_fft_grouped(AccelFftGroupTask *tasks_dev,
								int task_count,
								int fftlen,
								fcomplex *tmp_array,
								long long total_ffts,
								long long total_outputs,
								int max_task_ffts,
								int max_task_output_pairs,
								cudaStream_t stream)
{
	if (task_count <= 0 || total_ffts <= 0 || total_outputs <= 0 ||
		max_task_ffts <= 0 || max_task_output_pairs <= 0)
		return;
	if (total_ffts > INT_MAX)
	{
		fprintf(stderr, "Grouped cuFFT batch is too large: %lld\n", total_ffts);
		exit(EXIT_FAILURE);
	}

	accel_nvtx_push("do_fft_grouped_gpu");
	cufftHandle cu_plan = get_or_create_cufft_plan(fftlen, (int)total_ffts, stream);

	int threads_pre = 256;
	int half_fftlen = fftlen / 2;
	int blocks_pre_x = (half_fftlen + threads_pre - 1) / threads_pre;
	if (half_fftlen <= 0)
	{
		fprintf(stderr, "Grouped pre-FFT requires positive half FFT length\n");
		exit(EXIT_FAILURE);
	}
	if (max_task_ffts > 65535 || task_count > 65535)
	{
		fprintf(stderr,
				"Grouped pre-FFT grid exceeds CUDA y/z limits (max_task_ffts=%d task_count=%d)\n",
				max_task_ffts, task_count);
		exit(EXIT_FAILURE);
	}
	dim3 blocks_pre((unsigned int)blocks_pre_x, (unsigned int)max_task_ffts,
					(unsigned int)task_count);

	accel_nvtx_push("pre_fft_grouped_kernel");
	pre_fft_grouped_segmented_kernel<<<blocks_pre, threads_pre, 0, stream>>>(
		tasks_dev, task_count, tmp_array, fftlen, max_task_ffts);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());

	accel_nvtx_push("cufft_inverse_grouped");
	CHECK_CUFFT_ERRORS(cufftExecC2C(cu_plan, (cufftComplex *)tmp_array,
								   (cufftComplex *)tmp_array,
								   CUFFT_INVERSE));
	accel_nvtx_pop();

	int threads_after = 256;
	int blocks_after_x =
		(max_task_output_pairs + threads_after - 1) / threads_after;
	if (max_task_ffts > 65535 || task_count > 65535)
	{
		fprintf(stderr,
				"Grouped after-FFT grid exceeds CUDA y/z limits (max_task_ffts=%d task_count=%d)\n",
				max_task_ffts, task_count);
		exit(EXIT_FAILURE);
	}
	dim3 blocks_after((unsigned int)blocks_after_x,
					  (unsigned int)max_task_ffts,
					  (unsigned int)task_count);

	accel_nvtx_push("after_fft_grouped_kernel");
	after_fft_grouped_segmented_kernel<<<blocks_after, threads_after, 0, stream>>>(
		tasks_dev, task_count, tmp_array, fftlen, max_task_ffts,
		max_task_output_pairs);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
	accel_nvtx_pop();
}

static void launch_pre_fft_grouped_accumulate_group(
	AccelFftAccumulateTask *tasks_dev,
	AccelFftPreTile *tiles_dev,
	int tile_count,
	int fftlen,
	fcomplex *tmp_array,
	cudaStream_t stream, bool tile_first, int pre_bt)
{
	if (tile_count <= 0)
		return;

	constexpr int PRE_BK = 128;
	constexpr int PRE_ZT = ACCEL_GROUPED_PRE_ZT;
	int half_fftlen = fftlen / 2;
	int blocks_pre_x = (half_fftlen + PRE_BK - 1) / PRE_BK;
	if (half_fftlen <= 0)
	{
		fprintf(stderr, "Grouped accumulator pre-FFT requires positive FFT length\n");
		exit(EXIT_FAILURE);
	}
	int blocks_pre_y = tile_count < 65535 ? tile_count : 65535;
	int blocks_pre_z = (tile_count + blocks_pre_y - 1) / blocks_pre_y;
	if (blocks_pre_z > 65535)
	{
		fprintf(stderr,
				"Grouped accumulator compact pre grid exceeds CUDA z limit "
				"(tile_count=%d)\n",
				tile_count);
		exit(EXIT_FAILURE);
	}
	dim3 threads_pre(PRE_BK, PRE_ZT, 1);
	dim3 blocks_pre((unsigned int)blocks_pre_x, (unsigned int)blocks_pre_y,
					(unsigned int)blocks_pre_z);

	// Hold the spectral strip fixed while neighboring blocks reuse template samples.
	if (tile_first)
		blocks_pre = dim3(tile_count, blocks_pre_x);

	accel_nvtx_push("pre_fft_grouped_accumulate_compact_kernel");
    /* Reuse each float4 template sample over 2, 4 or 8 frequency rows.
     * The host tiling table uses the identical batch stride. The complex
     * multiply and output addressing are unchanged. */
    if (pre_bt == 8)
        pre_fft_grouped_accumulate_compact_kernel<PRE_BK, PRE_ZT, 8>
            <<<blocks_pre, threads_pre, 0, stream>>>(
                tasks_dev, tiles_dev, tile_count, tmp_array, fftlen, tile_first);
    else if (pre_bt == 4)
        pre_fft_grouped_accumulate_compact_kernel<PRE_BK, PRE_ZT, 4>
            <<<blocks_pre, threads_pre, 0, stream>>>(
                tasks_dev, tiles_dev, tile_count, tmp_array, fftlen, tile_first);
    else
        pre_fft_grouped_accumulate_compact_kernel<PRE_BK, PRE_ZT, ACCEL_GROUPED_PRE_BT>
            <<<blocks_pre, threads_pre, 0, stream>>>(
                tasks_dev, tiles_dev, tile_count, tmp_array, fftlen, tile_first);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
}

static void run_cufft_grouped_accumulate_group(const char *mode,
												int stage,
												int group_idx,
												int group_count,
												int fftlen,
												fcomplex *tmp_array,
												long long total_ffts,
												long long tmp_base_elems,
												int tile_count,
												cudaStream_t stream)
{
	if (total_ffts <= 0)
		return;
	if (fftlen <= 0)
	{
		fprintf(stderr,
				"Grouped accumulator cuFFT FFT length is invalid: "
				"mode=%s stage=%d group=%d fftlen=%d total_ffts=%lld\n",
				mode, stage, group_idx, fftlen, total_ffts);
		exit(EXIT_FAILURE);
	}
	if (total_ffts > INT_MAX)
	{
		fprintf(stderr,
				"Grouped accumulator cuFFT batch is too large: "
				"mode=%s stage=%d group=%d total_ffts=%lld\n",
				mode, stage, group_idx, total_ffts);
		exit(EXIT_FAILURE);
	}

	cufftHandle cu_plan;
	CufftParams params = {};
	params.rank = 1;
	params.n[0] = fftlen;
	params.istride = 1;
	params.ostride = 1;
	params.idist = fftlen;
	params.odist = fftlen;
	params.batch = (int)total_ffts;
	size_t workSize = 0;

	int cache_hit = find_in_cache(&params, &cu_plan, &workSize);
	if (accel_diag_cufft_enabled())
	{
		accel_diag_print_runtime_once();
		accel_diag_print_plan_context("before cufftPlan1d/cache",
									  mode, stage, group_idx, group_count,
									  fftlen, total_ffts, tmp_base_elems,
									  tile_count, cache_hit, tmp_array,
									  stream);
	}
	if (accel_diag_memlog_enabled())
	{
		accel_diag_dump_mem("before cufftPlan1d/cache", mode, stage,
							group_idx, group_count, fftlen, total_ffts);
	}

	if (!cache_hit)
	{
		CHECK_CUFFT_ERRORS(cufftCreate(&cu_plan));
		CHECK_CUFFT_ERRORS(cufftSetAutoAllocation(cu_plan, 0));
		cufftResult_t plan_err =
			cufftMakePlan1d(cu_plan, fftlen, CUFFT_C2C, (int)total_ffts, &workSize);
		if (plan_err != CUFFT_SUCCESS)
		{
			accel_diag_print_runtime_once();
			accel_diag_print_plan_context("cufftMakePlan1d failed", mode, stage,
										  group_idx, group_count, fftlen,
										  total_ffts, tmp_base_elems,
										  tile_count, cache_hit, tmp_array,
										  stream);
			accel_diag_dump_mem("after cufftMakePlan1d failure", mode, stage,
								group_idx, group_count, fftlen, total_ffts);
			fprintf(stderr, "cuFFT error %d:%s at %s:%d\n", plan_err,
					_cudaGetErrorEnum(plan_err), __FILE__, __LINE__);
			exit(1);
		}
		if (accel_diag_memlog_enabled())
		{
			accel_diag_dump_mem("after cufftMakePlan1d", mode, stage, group_idx,
								group_count, fftlen, total_ffts);
		}
		add_to_cache(&params, cu_plan, workSize);
	}

	if (workSize > 0)
	{
		ensure_cufft_shared_workspace(workSize);
		CHECK_CUFFT_ERRORS(cufftSetWorkArea(cu_plan, g_cufft_shared_workspace));
	}
	CHECK_CUFFT_ERRORS(cufftSetStream(cu_plan, stream));

	accel_nvtx_push("cufft_inverse_grouped_accumulate");
	CHECK_CUFFT_ERRORS(cufftExecC2C(cu_plan, (cufftComplex *)tmp_array,
								   (cufftComplex *)tmp_array,
								   CUFFT_INVERSE));
	accel_nvtx_pop();
}

static void launch_after_fft_grouped_accumulate_stage(
	AccelFftAccumulateTask *tasks_dev,
	int task_count,
	float *fundamental_powers,
	fcomplex *tmp_array,
	int batch_size,
	int fundamental_numws,
	int fundamental_numzs,
	int fundamental_numrs,
	long long fundamental_size,
	cudaStream_t stream,
	int first_stage, int stage,
	int numharmstages,
	SearchValue *search_results,
	unsigned long long int *search_nums,
	long long pre_size,
	int max_searchnum,
	int *too_large, bool slice_layout, bool power_store, int rind_phase,
    bool native_sm86, AccelPowerLayout power_layout)
{
	if (task_count <= 0)
		return;
	if (task_count > ACCEL_STAGE_GROUPED_MAX_TASKS)
	{
		fprintf(stderr, "Grouped accumulator stage task count exceeds shared metadata capacity: %d\n",
				task_count);
		exit(EXIT_FAILURE);
	}
	/* Keep each block within one DM. For H16/H32 at zmax=200,
	 * adjacent z planes reuse the same subharmonic r lookup. */
	const bool r_first = fundamental_numws == 1 && fundamental_numzs > 1 && batch_size <= 65535;
	const bool tile_z = r_first && fundamental_numzs == 201 &&
        (numharmstages == 5 || numharmstages == 6);
	constexpr int tile_rows = 4;
	const int threads_after = tile_z ? 128 : 256;
	const int points_per_block = threads_after * ACCEL_GROUPED_R_PER_THREAD;
	const int r_blocks = (fundamental_numrs + points_per_block - 1) / points_per_block;
	const int z_blocks = tile_z ? (fundamental_numzs + tile_rows - 1) / tile_rows
	                            : fundamental_numzs;
	dim3 blocks_after = r_first ? dim3(r_blocks, z_blocks, batch_size)
	                            : dim3(fundamental_numws * batch_size, z_blocks, r_blocks);

	accel_nvtx_push("after_fft_grouped_accumulate_all_tasks_kernel");
	static const char *pair_flag = getenv("ACCEL_AFTER_PAIR_READ");
    /* Native Ampere explicit convolution: integer maps reduce measured
     * gather time. The two-task alternative is opt-in and must never
     * run with static compact stores, which failed bitwise parity. */
    const bool pair_read = tile_z && native_sm86 && !power_store &&
        pair_flag && strcmp(pair_flag, "1") == 0;
    static const char *rind_flag = getenv("ACCEL_AFTER_INTEGER_RIND");
    const bool integer_rind = tile_z && !pair_read && rind_phase >= 0 &&
        (rind_flag ? strcmp(rind_flag, "1") == 0 : native_sm86);
    auto kernel = power_store ? after_fft_grouped_accumulate_all_tasks_kernel<1, true> :
                                after_fft_grouped_accumulate_all_tasks_kernel<1>;
    if (integer_rind)
        kernel = power_store ? after_fft_grouped_accumulate_all_tasks_kernel<tile_rows, true, false, true> :
                               after_fft_grouped_accumulate_all_tasks_kernel<tile_rows, false, false, true>;
    else if (tile_z) {
        if (power_store)
            kernel = after_fft_grouped_accumulate_all_tasks_kernel<tile_rows, true, false>;
        else
            kernel = pair_read ? after_fft_grouped_accumulate_all_tasks_kernel<tile_rows, false, true> :
                                 after_fft_grouped_accumulate_all_tasks_kernel<tile_rows, false, false>;
    }
	kernel<<<blocks_after, threads_after, 0, stream>>>(
			tasks_dev, task_count, fundamental_powers, tmp_array,
			fundamental_numws, fundamental_numzs, fundamental_numrs,
			fundamental_size, first_stage, stage, numharmstages, batch_size,
			search_results, search_nums, pre_size, max_searchnum,
			too_large, r_first, slice_layout, rind_phase, power_layout);
	accel_nvtx_pop();
	CUDA_CHECK(cudaGetLastError());
}

#ifdef ACCEL_HAVE_CUFFT_LOAD_CALLBACK
#include "fft_load_callback.cuh"
#endif

extern "C" void do_fft_grouped_accumulate_pass(
	AccelFftAccumulateTask *tasks_dev,
	int task_count,
	AccelFftPreTile *tiles_dev,
	int group_count,
	const int *group_fftlen,
	const long long *group_tmp_base_elems,
	const long long *group_total_ffts,
	const int *group_tile_start,
	const int *group_tile_count,
	int batch_size,
	ffdotpows_cu *fundamental_array,
	fcomplex *tmp_array,
	cudaStream_t stream,
	cudaEvent_t pre_done_event,
	cudaEvent_t cufft_done_event,
	cudaEvent_t after_done_event,
	int stage,
	int numharmstages,
	SearchValue *search_results,
	unsigned long long int *search_nums,
	long long pre_size,
	int max_searchnum,
	int *too_large, int first_stage, int pre_bt,
    const AccelFftAccumulateTask *tasks_host, int rind_phase)
{
	if (tasks_dev == NULL || task_count <= 0 || group_count <= 0 ||
		tiles_dev == NULL || fundamental_array == NULL ||
		tmp_array == NULL)
		return;
	if (group_fftlen == NULL || group_tmp_base_elems == NULL ||
		group_total_ffts == NULL || group_tile_start == NULL ||
		group_tile_count == NULL)
	{
		fprintf(stderr, "Invalid grouped accumulator execution metadata\n");
		exit(EXIT_FAILURE);
	}

	int fundamental_numws = fundamental_array[0].numws;
	int fundamental_numzs = fundamental_array[0].numzs;
	int fundamental_numrs = fundamental_array[0].numrs;
	if (batch_size <= 0 || fundamental_numws <= 0 ||
		fundamental_numzs <= 0 || fundamental_numrs <= 0 ||
		fundamental_array[0].powers == NULL)
	{
		fprintf(stderr, "Invalid grouped accumulator fundamental descriptor\n");
		exit(EXIT_FAILURE);
	}
	if (first_stage <= 0 || first_stage > stage || stage >= numharmstages || search_results == NULL ||
		search_nums == NULL || too_large == NULL)
	{
		fprintf(stderr, "Invalid grouped accumulator fused-search metadata\n");
		exit(EXIT_FAILURE);
	}
	long long fundamental_size =
		(long long)fundamental_numws *
		(long long)fundamental_numzs *
		(long long)fundamental_numrs;

	accel_diag_check_group_layout("single", stage, group_count, group_fftlen,
								  group_tmp_base_elems, group_total_ffts,
								  group_tile_start, group_tile_count);

	accel_nvtx_push("do_fft_grouped_accumulate_stage");
	bool slice_layout = false;
    bool power_store = false;
    AccelPowerLayout power_layout{};
    bool native_sm86 = false;
    if (group_count > ACCEL_STAGE_GROUPED_MAX_TASKS || task_count > ACCEL_STAGE_GROUPED_MAX_TASKS) {
        fprintf(stderr, "Grouped FFT metadata exceeds task capacity\n");
        exit(EXIT_FAILURE);
    }
    int dx_stride[ACCEL_STAGE_GROUPED_MAX_TASKS] = {};
#ifdef ACCEL_HAVE_CUFFTDX
    /* Use DX for every compatible group, independent of zmax or harmonic
     * stage count. Each length retains its full-sized cuFFT backup. */
    for (int g = 0; g < group_count; g++)
        dx_stride[g] = dx_power_stride(tasks_host, task_count, batch_size, group_fftlen[g],
                                      group_total_ffts[g], group_tmp_base_elems[g]);
#endif
#ifdef ACCEL_HAVE_CUFFT_LOAD_CALLBACK
    bool callback_groups[ACCEL_STAGE_GROUPED_MAX_TASKS] = {};
    int power_stride[ACCEL_STAGE_GROUPED_MAX_TASKS] = {};
    size_t power_offsets[ACCEL_STAGE_GROUPED_MAX_TASKS] = {};
    const bool try_callback = fundamental_numws == 1 && fundamental_numzs == 201 &&
        numharmstages == 6 && want_fft_load_callback(batch_size);
#if CUDART_VERSION >= 13000 && !defined(ACCEL_LEGACY_CUFFT_LOAD)
    native_sm86 = fundamental_numws == 1 && fundamental_numzs == 201 &&
        (numharmstages == 5 || numharmstages == 6) &&
        !try_callback && callback_device_sm() == 86;
#endif
    size_t power_count = 0;
    if (try_callback) {
        for (int g = 0; g < group_count; g++) {
            if (dx_stride[g] || !callback_group_enabled(group_fftlen[g], batch_size) ||
                group_total_ffts[g] <= 0 || group_total_ffts[g] > INT_MAX)
                continue;
            power_stride[g] = fft_power_stride(tasks_host, task_count, batch_size, group_fftlen[g]);
            power_offsets[g] = power_count;
            power_count += (size_t)power_stride[g] * group_total_ffts[g];
        }
    }
    if (power_count && !reserve_compact_powers(power_count)) {
        fprintf(stderr, "Compact power allocation unavailable, using load-only callbacks\n");
        memset(power_stride, 0, sizeof(power_stride));
    }
#endif
	for (int group_idx = 0; group_idx < group_count; group_idx++)
	{
        if (dx_stride[group_idx])
            continue;
#ifdef ACCEL_HAVE_CUFFT_LOAD_CALLBACK
        /* The host groups all tasks of the same FFT length together. */
		if (try_callback && callback_group_enabled(group_fftlen[group_idx], batch_size)) {
			callback_groups[group_idx] = true;
			continue;
		}
#endif
		launch_pre_fft_grouped_accumulate_group(
			tasks_dev,
			tiles_dev + group_tile_start[group_idx],
			group_tile_count[group_idx],
			group_fftlen[group_idx],
			tmp_array,
			stream, numharmstages == 6 && fundamental_numws == 1 &&
				fundamental_numzs == 201 && batch_size >= 32 &&
				group_fftlen[group_idx] == 4096, pre_bt);
	}
	if (pre_done_event != NULL)
		CUDA_CHECK(cudaEventRecord(pre_done_event, stream));
	if (accel_diag_sync_pre_enabled())
	{
		accel_diag_print_runtime_once();
		fprintf(stderr,
				"[ACCEL_DIAG_SYNC_PRE] mode=single stage=%d "
				"synchronizing after grouped pre kernels\n",
				stage);
		CUDA_CHECK(cudaStreamSynchronize(stream));
		CUDA_CHECK(cudaGetLastError());
	}

	for (int group_idx = 0; group_idx < group_count; group_idx++)
	{
#ifdef ACCEL_HAVE_CUFFTDX
        if (dx_stride[group_idx]) {
            const int len = group_fftlen[group_idx], stride = dx_stride[group_idx];
            const long long base = group_tmp_base_elems[group_idx];
            float *out = reinterpret_cast<float *>(tmp_array + base);
            if (try_dx_group(tasks_dev, task_count, batch_size, len, group_total_ffts[group_idx],
                             base, out, stride, stream)) {
                power_layout.group[power_group_index(len)] = {out, base, stride, true};
                power_store = true;
                continue;
            }
            /* Allocation or kernel-resource rejection occurred before FFT
             * launch. Rebuild the skipped explicit product and use cuFFT. */
            launch_pre_fft_grouped_accumulate_group(tasks_dev, tiles_dev + group_tile_start[group_idx],
                group_tile_count[group_idx], len, tmp_array, stream,
                batch_size >= 32 && len == 4096, pre_bt);
        }
#endif
#ifdef ACCEL_HAVE_CUFFT_LOAD_CALLBACK
		if (callback_groups[group_idx]) {
			const long long base = group_tmp_base_elems[group_idx];
			const int len = group_fftlen[group_idx];
            bool stored = false;
            const int stride = power_stride[group_idx];
            float *powers = stride ? g_compact_powers + power_offsets[group_idx] : nullptr;
            if (try_fft_load_callback(tasks_dev, task_count, group_total_ffts[group_idx], batch_size,
                base, tmp_array + base, stream, len, powers, stride, &stored)) {
                if (len == 4096)
                    slice_layout = callback_slice_layout(batch_size);
                if (stored) {
                    power_layout.group[power_group_index(len)] = {powers, base, stride, len == 4096 && slice_layout};
                    power_store = true;
                }
				continue;
			}
			launch_pre_fft_grouped_accumulate_group(tasks_dev, tiles_dev + group_tile_start[group_idx],
				group_tile_count[group_idx], group_fftlen[group_idx], tmp_array, stream,
                batch_size >= 32 && group_fftlen[group_idx] == 4096, pre_bt);
		}
#endif
		run_cufft_grouped_accumulate_group(
			"single",
			stage,
			group_idx,
			group_count,
			group_fftlen[group_idx],
			tmp_array + group_tmp_base_elems[group_idx],
			group_total_ffts[group_idx],
			group_tmp_base_elems[group_idx],
			group_tile_count[group_idx],
			stream);
	}
	if (cufft_done_event != NULL)
		CUDA_CHECK(cudaEventRecord(cufft_done_event, stream));

	launch_after_fft_grouped_accumulate_stage(
		tasks_dev,
		task_count,
		fundamental_array[0].powers,
		tmp_array,
		batch_size,
		fundamental_numws,
		fundamental_numzs,
		fundamental_numrs,
		fundamental_size,
		stream,
		first_stage, stage,
		numharmstages,
		search_results,
		search_nums,
		pre_size,
		max_searchnum,
		too_large, slice_layout, power_store, rind_phase, native_sm86, power_layout);
	if (after_done_event != NULL)
		CUDA_CHECK(cudaEventRecord(after_done_event, stream));
	accel_nvtx_pop();
}

extern "C" void do_fft_grouped_accumulate_stage(
	AccelFftAccumulateTask *tasks_dev,
	int task_count,
	AccelFftPreTile *tiles_dev,
	int group_count,
	const int *group_fftlen,
	const long long *group_tmp_base_elems,
	const long long *group_total_ffts,
	const int *group_tile_start,
	const int *group_tile_count,
	int batch_size,
	ffdotpows_cu *fundamental_array,
	fcomplex *tmp_array,
	cudaStream_t stream,
	cudaEvent_t pre_done_event,
	cudaEvent_t cufft_done_event,
	cudaEvent_t after_done_event,
	int stage,
	int numharmstages,
	SearchValue *search_results,
	unsigned long long int *search_nums,
	long long pre_size,
	int max_searchnum,
	int *too_large)
{
    do_fft_grouped_accumulate_pass(tasks_dev, task_count, tiles_dev,
        group_count, group_fftlen, group_tmp_base_elems, group_total_ffts,
        group_tile_start, group_tile_count, batch_size, fundamental_array,
        tmp_array, stream, pre_done_event, cufft_done_event, after_done_event,
        stage, numharmstages, search_results, search_nums, pre_size,
        max_searchnum, too_large, stage, ACCEL_GROUPED_PRE_BT, NULL, -1);
}
