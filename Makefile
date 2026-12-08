CXX ?= g++
CC ?= gcc
CUDA_PATH ?= /usr/local/cuda
NVCC ?= $(CUDA_PATH)/bin/nvcc
PRESTO_PATH ?= $(CURDIR)/vendor/presto_core

CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fopenmp -I./include -I$(CUDA_PATH)/include
CFLAGS := -O3 -std=gnu11 -Wall -Wextra -Werror=implicit-function-declaration -fopenmp -fPIC
CUDA_TOOLKIT_VERSION := $(shell awk '/^\#define CUDA_VERSION / {print $$3; exit}' $(CUDA_PATH)/include/cuda.h 2>/dev/null)
DEFAULT_CUDA_ARCHS := 80 86
ifeq ($(CUDA_TOOLKIT_VERSION),11030)
# Match the native targets shipped in the CUDA 11.3 image.
DEFAULT_CUDA_ARCHS := 60 61 70 75 80 86
endif
GPU_ARCH_FLAGS ?= $(foreach sm,$(DEFAULT_CUDA_ARCHS),-gencode=arch=compute_$(sm),code=sm_$(sm)) -gencode=arch=compute_86,code=compute_86
NVCCFLAGS := -O3 -std=c++17 $(GPU_ARCH_FLAGS) -Xcompiler "-O3 -fopenmp -Wall" -I./include -I$(CUDA_PATH)/include
LDFLAGS := -L$(CUDA_PATH)/lib64 -Wl,-rpath,$(CUDA_PATH)/lib64 -lcudart -lcufft -lcfitsio -fopenmp -lm
ACCEL_CPPFLAGS := -I./include -I$(PRESTO_PATH)/include -I$(CUDA_PATH)/include $(shell pkg-config --cflags glib-2.0) -DUSEMMAP -DUSE_FFTW_MALLOC -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -DACCEL_STAGE_GROUPED_CUFFT=1
ACCEL_CUFFT_LIBS := -lcufft
ACCEL_CUFFT_MODE := explicit
ACCEL_LIBS = -L./lib -L$(CUDA_PATH)/lib64 $(ACCEL_CUFFT_LIBS) -ldl -lcudart -lfftw3f -lgsl -lgslcblas $(shell pkg-config --libs glib-2.0) -lm -fopenmp
# Inline Fresnel into response generation and allow independent kernel points
# to vectorize. Keep PRESTO's math flags and the original interpolation sum.
ACCEL_REFINE_INLINE_FLAGS := --param max-inline-insns-auto=1000 --param max-inline-insns-single=1000 --param inline-unit-growth=200
ACCEL_REFINE_FLAGS := -flto -ffast-math -fno-semantic-interposition $(ACCEL_REFINE_INLINE_FLAGS)
ACCEL_REFINE_OBJS := build/accel_fresnl.o build/accel_responses.o build/accel_rzinterp.o
ACCEL_OBJS := build/accelsearch_cmd.o build/accelsearch_lib.o build/accel_utils.o build/accel_utils_cu.o build/accel_kernels.o build/zapping.o $(ACCEL_REFINE_OBJS) build/accel_response_cache.o build/accel_gpu_refine.o build/accel_jerk_refine.o

COMMON_SRCS := src/header.cpp src/presto_inf.cpp src/dm_utils.cpp src/raw_io.cpp src/native_rfi_cache.cpp
COMMON_OBJS := $(COMMON_SRCS:src/%.cpp=build/%.o)

CUDA_SRCS := src/cuda_common.cu src/iqrm_gpu.cu src/rfi_preprocess.cu src/dedisp_kernel.cu src/fold_kernel.cu
CUDA_OBJS := $(CUDA_SRCS:src/%.cu=build/%.o)

BINS := bin/calc_dmlist bin/pulsar_dedisp bin/pulsar_fold bin/prepfoldzz bin/accelsearch_cu_list bin/prepfold

all: $(BINS) lib/libsinglepulse_fft.so

# Build the bundled CPU library before any CUDA executable links against it.
PRESTO_CORE_SOURCES := $(wildcard $(PRESTO_PATH)/src/*.c $(PRESTO_PATH)/include/*.h) $(PRESTO_PATH)/src/Makefile
$(PRESTO_PATH)/lib/libpresto.so: $(PRESTO_CORE_SOURCES)
	$(MAKE) -C $(PRESTO_PATH)/src libpresto

lib/libpresto.so: $(PRESTO_PATH)/lib/libpresto.so
	@mkdir -p lib
	cp $< $@

$(PRESTO_PATH)/bin/prepfold: $(PRESTO_CORE_SOURCES) $(PRESTO_PATH)/lib/libpresto.so
	$(MAKE) -C $(PRESTO_PATH)/src prepfold

bin/prepfold: $(PRESTO_PATH)/bin/prepfold
	@mkdir -p bin
	ln -sfn $(abspath $<) $@

lib/libsinglepulse_fft.so: src/singlepulse_fft.c lib/libpresto.so $(wildcard $(PRESTO_PATH)/include/*.h)
	$(CC) $(CFLAGS) -ffast-math -I$(PRESTO_PATH)/include -shared $< -o $@ -L./lib -lpresto -lm -Wl,--disable-new-dtags,-rpath,'$$ORIGIN'

build/%.o: src/%.cpp include/*.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%.o: src/%.cu include/*.h include/*.cuh
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

bin/calc_dmlist: $(COMMON_OBJS) tools/calc_dmlist.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) tools/calc_dmlist.cpp $(COMMON_OBJS) -o $@ $(LDFLAGS)

bin/pulsar_dedisp: $(COMMON_OBJS) $(CUDA_OBJS) build/barycentric.o src/pulsar_dedisp.cpp lib/libpresto.so
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/pulsar_dedisp.cpp $(COMMON_OBJS) $(CUDA_OBJS) build/barycentric.o -o $@ $(LDFLAGS) -L./lib -lpresto -lfftw3f -lgsl -lgslcblas -Wl,--disable-new-dtags,-rpath,'$$ORIGIN/../lib'

bin/pulsar_fold: $(COMMON_OBJS) $(CUDA_OBJS) build/barycentric.o src/pulsar_fold.cpp lib/libpresto.so
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/pulsar_fold.cpp $(COMMON_OBJS) $(CUDA_OBJS) build/barycentric.o -o $@ $(LDFLAGS) -L./lib -lpresto -lfftw3f -lgsl -lgslcblas -Wl,--disable-new-dtags,-rpath,'$$ORIGIN/../lib'

bin/prepfoldzz: src/prepfold/prepfoldzz.c src/prepfold/foldzz.c src/prepfold/dcdflib.c include/prepfoldzz.h include/struchzz.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -I./include src/prepfold/prepfoldzz.c src/prepfold/foldzz.c src/prepfold/dcdflib.c -o $@ -lfftw3f -lpgplot -lcpgplot -lX11 -lm -lgsl -lgslcblas

build/accel_utils.o build/accel_utils_cu.o build/accel_kernels.o \
build/accel_gpu_refine.o build/accel_jerk_refine.o: include/accelsearch_cmd.h

build/accelsearch_cmd.o: src/accelsearch/accelsearch_cmd.c include/accelsearch_cmd.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) -c $< -o $@

build/accelsearch_lib.o: src/accelsearch/accelsearch_lib.c include/accelsearch_cmd.h $(wildcard $(PRESTO_PATH)/include/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) -c $< -o $@

build/accel_utils.o build/zapping.o: build/%.o: $(PRESTO_PATH)/src/%.c $(wildcard $(PRESTO_PATH)/include/*.h) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) $(ACCEL_FIT_FLAGS) -c $< -o $@

build/accel_utils.o: ACCEL_FIT_FLAGS := -Dmax_rz_arr_harmonics=accel_max_rz_arr_harmonics -Dmax_rzw_arr_harmonics=accel_max_rzw_arr_harmonics

build/accel_jerk_refine.o: src/accelsearch/jerk_refine.c $(wildcard $(PRESTO_PATH)/include/*.h) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) -ffast-math -c $< -o $@

build/accel_gpu_refine.o: src/accelsearch/gpu_refine.cu $(wildcard src/accelsearch/refine_*.cuh) include/accel_gpu_refine.h Makefile
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $(ACCEL_CPPFLAGS) --fmad=false -Xcompiler -fPIC -c $< -o $@

$(ACCEL_REFINE_OBJS): build/accel_%.o: $(PRESTO_PATH)/src/%.c $(wildcard $(PRESTO_PATH)/include/*.h) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) $(ACCEL_REFINE_FLAGS) $(ACCEL_RESPONSE_CACHE_FLAGS) -Dpolevl=accel_polevl -Dp1evl=accel_p1evl -c $< -o $@

build/accel_rzinterp.o: ACCEL_RESPONSE_CACHE_FLAGS := -Dgen_z_response=accel_cached_z_response -Dvect_free=accel_release_response
build/accel_responses.o: ACCEL_RESPONSE_CACHE_FLAGS := -Dgen_cvect=accel_alloc_z_response

build/accel_response_cache.o: src/accelsearch/response_cache.c $(wildcard $(PRESTO_PATH)/include/*.h) Makefile
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) $(ACCEL_REFINE_FLAGS) -c $< -o $@

# PISCES owns its CUDA search implementation; PRESTO provides the shared C API.
build/accel_utils_cu.o: src/accelsearch/accel_utils_cu.c $(wildcard $(PRESTO_PATH)/include/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) -c $< -o $@

# Modern cuFFT embeds LTO IR. CUDA 11.3 provides callbacks via device-linked static cuFFT.
ACCEL_STATIC_CUFFT ?= 1
ifneq ($(shell grep -l 'cufftXtSetJITCallback' $(CUDA_PATH)/include/cufftXt.h 2>/dev/null),)
ACCEL_CUFFT_MODE := jit
ACCEL_LOAD_CALLBACK_HEADER := build/accel_fft_load_fatbin.h
ACCEL_LOAD_CALLBACK_FLAGS := -DACCEL_HAVE_CUFFT_LOAD_CALLBACK -Isrc/accelsearch -Ibuild

$(ACCEL_LOAD_CALLBACK_HEADER): src/accelsearch/fft_load_product.cu src/accelsearch/fft_product_row.cuh $(PRESTO_PATH)/include/rawtype.h Makefile
	@mkdir -p build
	$(NVCC) -O3 -dc -fatbin -I$(PRESTO_PATH)/include -gencode=arch=compute_75,code=lto_75 -o build/accel_fft_load.fatbin $<
	$(CUDA_PATH)/bin/bin2c --name accel_fft_load_fatbin --static --const build/accel_fft_load.fatbin > $@.tmp
	mv $@.tmp $@
else ifeq ($(ACCEL_STATIC_CUFFT),1)
ifeq ($(CUDA_TOOLKIT_VERSION),11030)
ifneq ($(wildcard $(CUDA_PATH)/lib64/libcufft_static.a),)
ACCEL_CUFFT_MODE := legacy
ACCEL_LOAD_CALLBACK_FLAGS := -DACCEL_HAVE_CUFFT_LOAD_CALLBACK -DACCEL_LEGACY_CUFFT_LOAD -Isrc/accelsearch
ACCEL_CUFFT_LIBS := -Wl,--exclude-libs,libcufft_static.a:libculibos.a -lcufft_static -lculibos -lpthread
ACCEL_OBJS += build/fft_load_legacy.o build/fft_load_legacy_link.o

build/fft_load_legacy.o: src/accelsearch/fft_load_legacy.cu src/accelsearch/fft_product_row.cuh $(PRESTO_PATH)/include/rawtype.h Makefile
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) $(ACCEL_CPPFLAGS) -dc -Xcompiler -fPIC $< -o $@

build/fft_load_legacy_link.o: build/fft_load_legacy.o Makefile
	$(NVCC) $(NVCCFLAGS) -dlink -Xcompiler -fPIC $< -L$(CUDA_PATH)/lib64 -lcufft_static -o $@
endif
endif
endif

# cuFFTDx is header-only. Compile its kernels in separate native-SM objects
# so Pascal and builds without MathDx retain the original cuFFT code.
# CUDA 11 uses the validated 1.5.0 headers, CUDA 13 uses 1.6.x headers.
# Volta is opt-in until its scientific and performance tests have run on SM70.
ACCEL_DX ?= auto
ACCEL_DX_ARCHS ?= 75 86
ACCEL_DX_PTXAS_FLAGS ?=
CUDA_IS_13 := $(shell test "$(CUDA_TOOLKIT_VERSION)" -ge 13000 2>/dev/null && echo yes)
CUDA_IS_DX_LEGACY := $(shell test "$(CUDA_TOOLKIT_VERSION)" -ge 11000 2>/dev/null && echo yes)
ifeq ($(CUDA_IS_13),yes)
CUFFTDX_COMPAT_VERSIONS := 10600 10601
CUFFTDX_CANDIDATES := /opt/mathdx $(CUDA_PATH) $(HOME)/cpm_src/mathdx/nvidia/mathdx/25.12 .deps/mathdx-25.12
DX_SUPPORTED_ARCHS := 75 86 89
else
CUFFTDX_COMPAT_VERSIONS := $(if $(filter yes,$(CUDA_IS_DX_LEGACY)),10500)
CUFFTDX_CANDIDATES := .deps/mathdx-25.06 /opt/mathdx $(CUDA_PATH)
DX_SUPPORTED_ARCHS := 70 75 86 89
endif
dx_header_version = $(shell awk '/^\#define CUFFTDX_VERSION / {print $$3; exit}' $(1)/include/cufftdx/cufftdx_version.hpp 2>/dev/null)
CUFFTDX_ROOT ?= $(firstword $(foreach dir,$(CUFFTDX_CANDIDATES),$(if $(filter $(CUFFTDX_COMPAT_VERSIONS),$(call dx_header_version,$(dir))),$(dir))))
CUFFTDX_VERSION := $(call dx_header_version,$(CUFFTDX_ROOT))
CUFFTDX_CUTLASS_INCLUDE ?= $(firstword $(foreach dir,$(CUFFTDX_ROOT)/include $(CUFFTDX_ROOT)/external/cutlass/include,$(if $(wildcard $(dir)/cutlass/cutlass.h),$(dir))))
DX_VERSION_OK := $(filter $(CUFFTDX_COMPAT_VERSIONS),$(CUFFTDX_VERSION))
DX_NATIVE_ARCHS := $(foreach sm,$(filter $(DX_SUPPORTED_ARCHS),$(ACCEL_DX_ARCHS)),$(if $(findstring sm_$(sm),$(NVCCFLAGS)),$(sm)))
ACCEL_DX_SMS :=
ifneq ($(filter $(ACCEL_DX),auto 1 0),$(ACCEL_DX))
$(error ACCEL_DX must be auto, 1, or 0)
endif
ifneq ($(ACCEL_DX),0)
ifneq ($(and $(DX_VERSION_OK),$(CUFFTDX_CUTLASS_INCLUDE),$(DX_NATIVE_ARCHS)),)
ACCEL_DX_SMS := $(sort $(DX_NATIVE_ARCHS))
ACCEL_DX_CPPFLAGS := -DACCEL_HAVE_CUFFTDX $(foreach sm,$(ACCEL_DX_SMS),-DACCEL_DX_SM$(sm))
ACCEL_OBJS += $(foreach sm,$(ACCEL_DX_SMS),build/fft_fused_dx_sm$(sm).o)
else ifeq ($(ACCEL_DX),1)
$(error Requested cuFFTDx build needs compatible MathDx/CUTLASS headers and a supported native SM target ($(DX_SUPPORTED_ARCHS)))
endif
endif
DX_NVCCFLAGS := -O3 -std=c++17 -Xcompiler "-O3 -fPIC" -I./include -I$(PRESTO_PATH)/include -I$(CUFFTDX_ROOT)/include -I$(CUFFTDX_CUTLASS_INCLUDE)
build/fft_fused_dx_sm%.o: src/accelsearch/fft_fused_dx.cu src/accelsearch/fft_fused_dx_api.cuh src/accelsearch/fft_product_row.cuh include/accel_dx_bounds.h $(PRESTO_PATH)/include/rawtype.h build/cuda_config Makefile
	@mkdir -p build
	$(NVCC) $(DX_NVCCFLAGS) -gencode=arch=compute_$*,code=sm_$* -DACCEL_DX_NATIVE_SM=$* -DACCEL_DX_SM$* $(ACCEL_DX_PTXAS_FLAGS) -c $< -o $@

# Recompile CUDA objects when an incremental build changes its toolkit, target
# architectures, or cuFFT backend. Keep the stamp mtime on identical invocations.
.PHONY: cuda-config-force
build/cuda_config: cuda-config-force
	@mkdir -p build
	@printf '%s\n' '$(ACCEL_CUFFT_MODE)' '$(CUDA_TOOLKIT_VERSION)' '$(CUDA_PATH)' '$(NVCC)' '$(NVCCFLAGS)' '$(ACCEL_DX_SMS)' '$(CUFFTDX_VERSION)' '$(DX_NVCCFLAGS)' '$(ACCEL_DX_PTXAS_FLAGS)' > $@.tmp
	@if cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; fi

$(CUDA_OBJS) build/accel_kernels.o build/accel_gpu_refine.o build/fft_load_legacy.o \
build/accel_utils_cu.o build/accelsearch_lib.o $(ACCEL_LOAD_CALLBACK_HEADER): build/cuda_config

build/accel_kernels.o: src/accelsearch/accel_kernels.cu $(wildcard $(PRESTO_PATH)/include/*.h) $(ACCEL_LOAD_CALLBACK_HEADER) src/accelsearch/fft_load_callback.cuh src/accelsearch/fft_group_rows.cuh src/accelsearch/fft_product_row.cuh src/accelsearch/fft_fused_dx.cuh src/accelsearch/fft_fused_dx_api.cuh include/accel_dx_bounds.h src/accelsearch/rind_rounding.cuh Makefile
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fPIC $(ACCEL_CPPFLAGS) $(ACCEL_LOAD_CALLBACK_FLAGS) $(ACCEL_DX_CPPFLAGS) -c $< -o $@

lib/libaccelsearch_lib.so: $(ACCEL_OBJS) lib/libpresto.so
	$(CXX) -O3 -flto -fno-semantic-interposition $(ACCEL_REFINE_INLINE_FLAGS) -shared -o $@ $(ACCEL_OBJS) $(ACCEL_LIBS) -lpresto -Wl,--disable-new-dtags,-rpath,'$$ORIGIN' -Wl,-rpath,$(CUDA_PATH)/lib64 -Wl,-z,defs

bin/accelsearch_cu_list: src/accelsearch/accelsearch_cu_list.c include/accelsearch_cmd.h include/accel_gpu_refine.h lib/libaccelsearch_lib.so
	@mkdir -p bin
	$(CC) $(CFLAGS) $(ACCEL_CPPFLAGS) $< -o $@ -laccelsearch_lib -lpresto $(ACCEL_LIBS) -Wl,--disable-new-dtags,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,$(CUDA_PATH)/lib64

clean:
	rm -f build/*.o build/cuda_config build/accel_fft_load.fatbin build/accel_fft_load_fatbin.h bin/calc_dmlist bin/pulsar_dedisp bin/pulsar_fold bin/prepfoldzz bin/accelsearch_cu_list lib/libaccelsearch_lib.so lib/libsinglepulse_fft.so

.PHONY: all clean
