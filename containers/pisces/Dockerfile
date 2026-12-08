# Build with build.sh: its filtered context contains the current local sources.
# Compatibility baseline: ../../Dockerfile_cuda11_Z01.gpu.
FROM docker.io/nvidia/cuda:11.3.1-devel-ubuntu20.04

ARG BUILD_JOBS=4
ARG PYTHON_VERSION=3.10.13
ARG ACCEL_DX=auto
ARG CUDA_ARCHS="60 61 70 75 80 86"
ARG CUDA_PTX_ARCH=86
ARG MULTI_WORKERS=4
ENV DEBIAN_FRONTEND=noninteractive TZ=Asia/Shanghai \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 PYTHONNOUSERSITE=1 \
    MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    autoconf automake build-essential ca-certificates curl gfortran git \
    libblas-dev libbz2-dev libcfitsio-dev liberfa-dev libffi-dev libfftw3-dev \
    libglib2.0-dev libgsl-dev liblzma-dev libncursesw5-dev libpng-dev \
    libreadline-dev libsqlite3-dev libssl-dev libtool libx11-dev \
    pgplot5 pkg-config ghostscript rsync tcsh tzdata xz-utils zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Build Python on the deployment baseline; never select a host-specific binary.
RUN curl -fsSL --retry 5 https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz -o /tmp/Python.tgz && \
    tar -xzf /tmp/Python.tgz -C /tmp && \
    cd /tmp/Python-${PYTHON_VERSION} && \
    ./configure --with-ensurepip=install && \
    make -j${BUILD_JOBS} && make altinstall && \
    ln -s /usr/local/bin/python3.10 /usr/local/bin/python3 && \
    ln -s /usr/local/bin/python3.10 /usr/local/bin/python && \
    cd / && rm -rf /tmp/Python* && \
    python3 -m venv /opt/pipeline-venv

ENV CUDA_HOME=/usr/local/cuda CUDA_PATH=/usr/local/cuda \
    PRESTO=/opt/presto TEMPO=/opt/tempo PISCES_HOME=/opt/pisces \
    MULTI_DIR=/code/Multi WARP_GFFA_PYTHON=/opt/warp_gffa/python PYTHONPATH=/opt/warp_gffa/python \
    WARP_GFFA_LIB=/opt/warp_gffa/lib/libwarp_gffa.so \
    COHERENT_SEARCH_BIN=/opt/CoherentSearch_C/bin/coherent_search \
    PISCES_PREPFOLD=/opt/presto/bin/prepfold \
    PGPLOT_DIR=/usr/lib/pgplot5 PGPLOT_FONT=/usr/lib/pgplot5/grfont.dat \
    PGPLOT_BACKGROUND=white PGPLOT_FOREGROUND=black PGPLOT_DEV=/null
ENV PATH="/opt/pipeline-venv/bin:/opt/pisces/bin:/opt/presto/bin:/opt/tempo/bin:/opt/CoherentSearch_C/bin:/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/opt/pisces/lib:/opt/presto/lib:/opt/CoherentSearch_C/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

RUN --mount=type=bind,source=wheels,target=/opt/wheels,readonly \
    export PIP_FIND_LINKS=/opt/wheels && \
    for wheel in /opt/wheels/*.whl; do \
        if [ -f "$wheel" ]; then python3 -m pip install --no-index --no-deps "$wheel" || exit; fi; \
    done && \
    python3 -m pip install 'pip==24.3.1' 'setuptools==59.8.0' 'wheel==0.41.3' 'numpy==1.26.4' && \
    python3 -m pip install 'scipy==1.11.3' 'astropy==6.0.1' 'matplotlib==3.8.4' \
        'future==1.0.0' 'six==1.17.0' 'iqrm==0.2.0' 'cupy-cuda11x==13.6.0' \
        'PyYAML==6.0.2' 'tqdm==4.66.1' 'opencv-python-headless==4.10.0.84' \
        'meson-python==0.17.1' 'meson==1.7.2' 'ninja==1.11.1.3' && \
    python3 -m pip install --no-build-isolation 'pyslalib==1.0.10'

COPY presto/ /opt/presto/
COPY pisces/tools/fix_presto_fftw_link.py /tmp/fix_presto_fftw_link.py
RUN python3 /tmp/fix_presto_fftw_link.py /opt/presto && \
    mkdir -p /opt/presto/bin /opt/presto/lib && \
    make -C /opt/presto/src cleaner && \
    make -C /opt/presto/src -j${BUILD_JOBS} libpresto && \
    make -C /opt/presto/src -j${BUILD_JOBS} realfft rednoise zapbirds prepfold accelsearch && \
    python3 -m pip install --no-build-isolation --no-deps /opt/presto

COPY tempo/ /opt/tempo/
RUN cd /opt/tempo && autoreconf --install && \
    ./configure --prefix=/opt/tempo && make clean && \
    make -j${BUILD_JOBS} && make install

COPY mathdx/ /opt/mathdx/
COPY pisces/ /opt/pisces/
RUN --mount=type=bind,source=astroflow-wheels,target=/tmp/astroflow-wheels,readonly \
    bash /tmp/astroflow-wheels/install.sh
RUN cp /opt/presto/lib/libpresto.so /opt/pisces/lib/ && \
    gencode="$(for arch in ${CUDA_ARCHS}; do printf '%s ' "-gencode=arch=compute_${arch},code=sm_${arch}"; done) -gencode=arch=compute_${CUDA_PTX_ARCH},code=compute_${CUDA_PTX_ARCH}" && \
    make -C /opt/pisces clean && \
    make -C /opt/pisces -j${BUILD_JOBS} CUDA_PATH=/usr/local/cuda \
        NVCC=/usr/local/cuda/bin/nvcc PRESTO_PATH=/opt/presto ACCEL_DX=${ACCEL_DX} \
        NVCCFLAGS="-O3 -std=c++17 ${gencode} -Xcompiler -O3,-fopenmp,-Wall -I./include -I/usr/local/cuda/include" && \
    ln -s /opt/presto/bin/prepfold /opt/pisces/bin/prepfold

COPY coherent/ /opt/CoherentSearch_C/
RUN make -C /opt/CoherentSearch_C clean && \
    make -C /opt/CoherentSearch_C -j${BUILD_JOBS} GPU=1 CUDA_DIR=/usr/local/cuda \
        FFTW_INC=/usr/include FFTW_LIB=/usr/lib/x86_64-linux-gnu \
        CUDA_ARCHS="${CUDA_ARCHS}" CUDA_PTX_ARCH=${CUDA_PTX_ARCH} \
        CFLAGS="-O3 -march=x86-64 -mtune=generic -ffp-contract=off -fopenmp -pthread -std=gnu11 -funroll-loops -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -fPIC"

COPY warp/ /opt/warp_gffa/
COPY container/cuda11_compat.py /tmp/cuda11_compat.py
# The repository's include/span implements the C++17 compatibility interface.
RUN python3 /tmp/cuda11_compat.py /opt/warp_gffa && \
    gencode="$(for arch in ${CUDA_ARCHS}; do printf '%s ' "-gencode=arch=compute_${arch},code=sm_${arch}"; done) -gencode=arch=compute_${CUDA_PTX_ARCH},code=compute_${CUDA_PTX_ARCH}" && \
    make -C /opt/warp_gffa clean && \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs make -C /opt/warp_gffa -j${BUILD_JOBS} \
        CUDA_HOME=/usr/local/cuda NVCC=/usr/local/cuda/bin/nvcc \
        CXXFLAGS="-O3 -std=c++17 -fPIC -MMD -MP" \
        NVCCFLAGS="-O3 -std=c++17 -MMD -MP ${gencode} -Xcompiler -fPIC"

COPY multi/ /code/Multi/
# Match the proven CUDA11_Z01 Multi stack instead of resolving newer packages.
RUN --mount=type=bind,source=wheels,target=/opt/wheels,readonly \
    export PIP_FIND_LINKS=/opt/wheels && \
    /usr/local/bin/python3.10 -m venv /code/Multi/.venv && \
    /code/Multi/.venv/bin/python -m pip install 'pip==24.3.1' 'setuptools==59.8.0' 'wheel==0.41.3' 'Cython==0.29.37' && \
    PYYAML_FORCE_CYTHON=1 /code/Multi/.venv/bin/python -m pip install --no-build-isolation 'PyYAML==5.4.1' && \
    /code/Multi/.venv/bin/python -m pip install 'tinygrad==0.10.2' 'matplotlib==3.8.4' \
        'numpy==1.22.4' 'scikit-learn==1.1.3' 'tqdm==4.66.1' 'scipy==1.11.3' 'future==1.0.0' 'six==1.17.0' && \
    sed -i "s/NUM_WORKERS:.*/NUM_WORKERS: ${MULTI_WORKERS}/" /code/Multi/config/global_cfg.yaml && \
    chmod 0666 /code/Multi/trained_model/*.pth && \
    mkdir -p /opt/pisces/container /work

COPY container/ /opt/pisces/container/
RUN ln -s /opt/pisces/container /opt/pisces-container
RUN python3 -c 'import ctypes; ctypes.CDLL("/opt/pisces/lib/libpresto.so")' && \
    python3 -c 'from presto import presto, ppgplot, sifting; from warp_gffa.searcher import WarpFfaSearcher' && \
    for entry in pisces_pipeline.py pisces_pipeline_CRAFTS.py pisces_pipeline_coherent.py pisces_pipeline_ffa.py pisces_pipeline_hybrid.py; do \
        python3 "/opt/pisces/pipeline/$entry" --help >/dev/null || exit 1; \
    done && \
    python3 -I -S /opt/pisces/pipeline/run_multi_predict.py --multi-dir /code/Multi --check-imports && \
    /code/Multi/.venv/bin/python /opt/pisces/container/check_multi_runtime.py && \
    /usr/local/cuda/bin/nvcc --version && \
    python3 -m pip freeze > /opt/pisces/container/pipeline-packages.txt && \
    /code/Multi/.venv/bin/python -m pip freeze > /opt/pisces/container/multi-packages.txt

ENV PYTHONPATH=/opt/warp_gffa/python UV_NO_SYNC=1
WORKDIR /work
CMD ["bash"]
