.DEFAULT_GOAL := all

NVCC ?= /usr/local/cuda/bin/nvcc
CXX ?= g++
CUDA_HOME ?= /usr/local/cuda

CUDA_ARCHS ?= 86
CUDA_PTX_ARCH ?= 86
CUDA_GENCODE = $(foreach arch,$(CUDA_ARCHS),-gencode arch=compute_$(arch),code=sm_$(arch)) -gencode arch=compute_$(CUDA_PTX_ARCH),code=compute_$(CUDA_PTX_ARCH)
NVCCFLAGS = -O3 -std=c++20 -MMD -MP $(CUDA_GENCODE) -Xcompiler -fPIC
CXXFLAGS = -O3 -std=c++20 -fPIC -MMD -MP
INCLUDES = -I./include -I$(CUDA_HOME)/include

CU_SRCS = \
    src/gaffa/ffa_cuda.cu \
    src/gaffa/cuda_memory.cu \
    src/gaffa/time_series_cuda.cu \
    src/gaffa/preprocessing_cuda.cu \
    src/gaffa/warp_cuda.cu \
    src/gaffa/warp_ffa_searcher.cu

CPP_SRCS = \
    src/gaffa/ffa_plan.cpp \
    src/gaffa/ffa_detection.cpp \
    src/gaffa/ffa_search.cpp \
    src/gaffa/ffa.cpp \
    src/gaffa/ffa_executor.cpp \
    src/gaffa/time_series.cpp \
    src/gaffa/preprocessing.cpp \
    src/gaffa/candidate.cpp \
    src/gaffa/harmonic.cpp \
    src/gaffa/ffa_peak.cpp \
    src/gaffa/warp_gffa_c_api.cpp

CU_OBJS = $(CU_SRCS:%.cu=%.o)
CPP_OBJS = $(CPP_SRCS:%.cpp=%.o)

$(CU_OBJS) $(CPP_OBJS): Makefile

-include $(CU_OBJS:.o=.d) $(CPP_OBJS:.o=.d)

TARGET_LIB = lib/libwarp_gffa.so
TARGET_CLI = bin/warp_gffa_cli

all: dirs $(TARGET_LIB) $(TARGET_CLI)

dirs:
	mkdir -p lib bin

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(TARGET_LIB): $(CU_OBJS) $(CPP_OBJS)
	$(CXX) -shared -fPIC $(CU_OBJS) $(CPP_OBJS) -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $(TARGET_LIB)

$(TARGET_CLI): src/gaffa/warp_gffa_cli.cpp $(TARGET_LIB)
	$(CXX) $(CXXFLAGS) $(INCLUDES) src/gaffa/warp_gffa_cli.cpp -L./lib -lwarp_gffa -L$(CUDA_HOME)/lib64 -lcudart -lcuda -o $(TARGET_CLI) -Wl,-rpath,'$$ORIGIN/../lib'

clean:
	rm -f $(CU_OBJS) $(CPP_OBJS) $(CU_OBJS:.o=.d) $(CPP_OBJS:.o=.d) $(TARGET_LIB) $(TARGET_CLI)

.PHONY: all dirs clean
