#include "cuda_common.cuh"

#define TILE_DIM 32
#define BLOCK_ROWS 16

// ==================== Unified Unpack & Stokes I Kernel ====================

__global__ void unpack_to_stokes_i_kernel(
    const uint8_t* __restrict__ raw,
    float* __restrict__ out,
    int nbits,
    int npol,
    size_t nsamp,
    int nchan
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = nsamp * nchan;
    if (idx >= total) return;

    size_t s = idx / nchan;
    int ch = idx % nchan;

    if (nbits == 8) {
        if (npol >= 2) {
            size_t base0 = (s * npol + 0) * nchan + ch;
            size_t base1 = (s * npol + 1) * nchan + ch;
            out[idx] = (float)raw[base0] + (float)raw[base1];
        } else {
            out[idx] = (float)raw[idx];
        }
    } else if (nbits == 1) {
        size_t byte_idx = s * ((nchan + 7) / 8) + (ch >> 3);
        int bit_offset = ch & 7;
        out[idx] = (float)((raw[byte_idx] >> bit_offset) & 1);
    } else if (nbits == 2) {
        size_t byte_idx = s * ((nchan + 3) / 4) + (ch >> 2);
        int shift = (ch & 3) * 2;
        out[idx] = (float)((raw[byte_idx] >> shift) & 3);
    } else if (nbits == 4) {
        size_t byte_idx = s * ((nchan + 1) / 2) + (ch >> 1);
        int shift = (ch & 1) * 4;
        out[idx] = (float)(((raw[byte_idx] >> shift) & 15) - 1);
    } else if (nbits == 16) {
        const uint16_t* values = reinterpret_cast<const uint16_t*>(raw);
        size_t base = (s * npol) * nchan + ch;
        out[idx] = (float)values[base];
        if (npol >= 2) out[idx] += (float)values[base + nchan];
    } else if (nbits == 32) {
        const float* fraw = reinterpret_cast<const float*>(raw);
        if (npol >= 2) {
            size_t base0 = (s * npol + 0) * nchan + ch;
            size_t base1 = (s * npol + 1) * nchan + ch;
            out[idx] = fraw[base0] + fraw[base1];
        } else {
            out[idx] = fraw[idx];
        }
    }
}

void launch_unpack_to_stokes_i(
    const void* d_raw,
    float* d_out,
    int nbits,
    int npol,
    size_t nsamp,
    int nchan,
    cudaStream_t stream
) {
    size_t total = nsamp * nchan;
    int tpb = 256;
    int blocks = (total + tpb - 1) / tpb;
    unpack_to_stokes_i_kernel<<<blocks, tpb, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(d_raw), d_out, nbits, npol, nsamp, nchan
    );
}

// ==================== Legacy Bit Unpack Kernels ====================

__global__ void unpack_1bit_kernel(
    const uint8_t* __restrict__ raw,
    float* __restrict__ out,
    size_t nsamp,
    int nchan
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = nsamp * nchan;
    if (idx >= total) return;

    size_t s = idx / nchan;
    int ch = idx % nchan;
    size_t byte_idx = s * ((nchan + 7) / 8) + (ch >> 3);
    int bit_offset = ch & 7;

    uint8_t b = raw[byte_idx];
    float val = (float)((b >> bit_offset) & 1);
    out[idx] = val;
}

__global__ void unpack_2bit_kernel(
    const uint8_t* __restrict__ raw,
    float* __restrict__ out,
    size_t nsamp,
    int nchan
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = nsamp * nchan;
    if (idx >= total) return;

    size_t s = idx / nchan;
    int ch = idx % nchan;
    size_t byte_idx = s * ((nchan + 3) / 4) + (ch >> 2);
    int shift = (ch & 3) * 2;

    uint8_t b = raw[byte_idx];
    float val = (float)((b >> shift) & 3);
    out[idx] = val;
}

__global__ void unpack_4bit_kernel(
    const uint8_t* __restrict__ raw,
    float* __restrict__ out,
    size_t nsamp,
    int nchan
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = nsamp * nchan;
    if (idx >= total) return;

    size_t s = idx / nchan;
    int ch = idx % nchan;
    size_t byte_idx = s * ((nchan + 1) / 2) + (ch >> 1);
    int shift = (ch & 1) * 4;

    uint8_t b = raw[byte_idx];
    float val = (float)(((b >> shift) & 15) - 1);
    out[idx] = val;
}

__global__ void u8_to_float_kernel(
    const uint8_t* __restrict__ raw,
    float* __restrict__ out,
    size_t total
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = (float)raw[idx];
}

void launch_u8_to_float(
    const uint8_t* d_in,
    float* d_out,
    size_t total_elements,
    cudaStream_t stream
) {
    int tpb = 256;
    int blocks = (total_elements + tpb - 1) / tpb;
    u8_to_float_kernel<<<blocks, tpb, 0, stream>>>(d_in, d_out, total_elements);
}

void launch_unpack_to_float(
    const void* d_raw,
    float* d_out,
    int nbits,
    size_t nsamp,
    int nchan,
    cudaStream_t stream
) {
    size_t total = nsamp * nchan;
    int tpb = 256;
    int blocks = (total + tpb - 1) / tpb;

    if (nbits == 1) {
        unpack_1bit_kernel<<<blocks, tpb, 0, stream>>>(reinterpret_cast<const uint8_t*>(d_raw), d_out, nsamp, nchan);
    } else if (nbits == 2) {
        unpack_2bit_kernel<<<blocks, tpb, 0, stream>>>(reinterpret_cast<const uint8_t*>(d_raw), d_out, nsamp, nchan);
    } else if (nbits == 4) {
        unpack_4bit_kernel<<<blocks, tpb, 0, stream>>>(reinterpret_cast<const uint8_t*>(d_raw), d_out, nsamp, nchan);
    } else if (nbits == 8) {
        u8_to_float_kernel<<<blocks, tpb, 0, stream>>>(reinterpret_cast<const uint8_t*>(d_raw), d_out, total);
    } else if (nbits == 32) {
        CUDA_CHECK(cudaMemcpyAsync(d_out, d_raw, total * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
}

// ==================== Polarization Sum ====================

__global__ void sum_pol_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ weights,
    size_t nsamp,
    int npol,
    int nchan
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = nsamp * nchan;
    if (idx >= total) return;

    size_t s = idx / nchan;
    int ch = idx % nchan;

    float stokes_i = 0.0f;
    if (npol >= 2) {
        float pol0 = in[s * (npol * nchan) + 0 * nchan + ch];
        float pol1 = in[s * (npol * nchan) + 1 * nchan + ch];
        stokes_i = pol0 + pol1;
    } else {
        stokes_i = in[idx];
    }

    if (weights != nullptr) {
        stokes_i *= weights[ch];
    }

    out[idx] = stokes_i;
}

void launch_sum_pol(
    const float* d_in,
    float* d_out,
    const float* d_weights,
    size_t nsamp,
    int npol,
    int nchan,
    cudaStream_t stream
) {
    size_t total = nsamp * nchan;
    int tpb = 256;
    int blocks = (total + tpb - 1) / tpb;
    sum_pol_kernel<<<blocks, tpb, 0, stream>>>(d_in, d_out, d_weights, nsamp, npol, nchan);
}

// ==================== Channel Mean & Mask Application ====================

__global__ void channel_mean_kernel(
    const float* __restrict__ data,
    float* __restrict__ means,
    int nsamp,
    int nchan
) {
    int chan = blockIdx.x * blockDim.x + threadIdx.x;
    if (chan >= nchan) return;

    float sum = 0.0f;
    for (int s = 0; s < nsamp; ++s) {
        sum += data[(size_t)s * nchan + chan];
    }
    means[chan] = sum / (float)nsamp;
}

void launch_channel_mean(
    const float* d_data,
    float* d_means,
    int nsamp,
    int nchan,
    cudaStream_t stream
) {
    int tpb = 256;
    int blocks = (nchan + tpb - 1) / tpb;
    channel_mean_kernel<<<blocks, tpb, 0, stream>>>(d_data, d_means, nsamp, nchan);
}

__global__ void apply_channel_mask_kernel(
    float* __restrict__ data,
    const uint8_t* __restrict__ mask,
    float replacement,
    int nsamp,
    int nchan
) {
    int chan = blockIdx.x * blockDim.x + threadIdx.x;
    if (chan >= nchan) return;

    if (mask[chan]) {
        for (int s = 0; s < nsamp; ++s) {
            data[(size_t)s * nchan + chan] = replacement;
        }
    }
}

void launch_apply_channel_mask(
    float* d_data,
    const uint8_t* d_mask,
    float replacement_val,
    int nsamp,
    int nchan,
    cudaStream_t stream
) {
    int tpb = 256;
    int blocks = (nchan + tpb - 1) / tpb;
    apply_channel_mask_kernel<<<blocks, tpb, 0, stream>>>(d_data, d_mask, replacement_val, nsamp, nchan);
}

// ==================== Zero-DM Kernels ====================

__global__ void zerodm_simple_kernel(
    float* __restrict__ data,
    const int* __restrict__ zap_mask,
    int valid_count,
    float bandpass,
    int nsamp,
    int nchan
) {
    int sample = blockIdx.x;
    if (sample >= nsamp) return;

    __shared__ float sh[256];
    int tid = threadIdx.x;
    sh[tid] = 0.0f;

    float local_sum = 0.0f;
    for (int chan = tid; chan < nchan; chan += blockDim.x) {
        if (zap_mask == nullptr || zap_mask[chan] == 0) {
            local_sum += data[(size_t)sample * nchan + chan];
        }
    }
    sh[tid] = local_sum;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 32; offset >>= 1) {
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
        }
        __syncthreads();
    }

    if (tid < 32) {
        volatile float *vsh = sh;
        if (blockDim.x >= 64) vsh[tid] += vsh[tid + 32];
        if (blockDim.x >= 32) vsh[tid] += vsh[tid + 16];
        if (blockDim.x >= 16) vsh[tid] += vsh[tid + 8];
        if (blockDim.x >= 8)  vsh[tid] += vsh[tid + 4];
        if (blockDim.x >= 4)  vsh[tid] += vsh[tid + 2];
        if (blockDim.x >= 2)  vsh[tid] += vsh[tid + 1];
    }
    __syncthreads();

    float mean = (valid_count > 0) ? (sh[0] / (float)valid_count) : 0.0f;

    for (int chan = tid; chan < nchan; chan += blockDim.x) {
        size_t idx = (size_t)sample * nchan + chan;
        if (zap_mask == nullptr || zap_mask[chan] == 0) {
            data[idx] = data[idx] - mean + bandpass;
        }
    }
}

void launch_zerodm_simple(
    float* d_data,
    const int* d_zap_mask,
    int valid_count,
    float bandpass,
    int nsamp,
    int nchan,
    cudaStream_t stream
) {
    dim3 grid(nsamp);
    dim3 block(256);
    zerodm_simple_kernel<<<grid, block, 0, stream>>>(d_data, d_zap_mask, valid_count, bandpass, nsamp, nchan);
}

__global__ void zerodm_weighted_kernel(
    float* __restrict__ data,
    const float* __restrict__ bandpass,
    const float* __restrict__ chanwts,
    const int* __restrict__ zap_mask,
    int nsamp,
    int nchan
) {
    int sample = blockIdx.x;
    if (sample >= nsamp) return;

    __shared__ float sh[256];
    int tid = threadIdx.x;
    sh[tid] = 0.0f;

    float local_sum = 0.0f;
    for (int chan = tid; chan < nchan; chan += blockDim.x) {
        if (zap_mask == nullptr || zap_mask[chan] == 0) {
            local_sum += data[(size_t)sample * nchan + chan];
        }
    }
    sh[tid] = local_sum;
    __syncthreads();

    for (int offset = blockDim.x >> 1; offset > 32; offset >>= 1) {
        if (tid < offset) {
            sh[tid] += sh[tid + offset];
        }
        __syncthreads();
    }

    if (tid < 32) {
        volatile float *vsh = sh;
        if (blockDim.x >= 64) vsh[tid] += vsh[tid + 32];
        if (blockDim.x >= 32) vsh[tid] += vsh[tid + 16];
        if (blockDim.x >= 16) vsh[tid] += vsh[tid + 8];
        if (blockDim.x >= 8)  vsh[tid] += vsh[tid + 4];
        if (blockDim.x >= 4)  vsh[tid] += vsh[tid + 2];
        if (blockDim.x >= 2)  vsh[tid] += vsh[tid + 1];
    }
    __syncthreads();

    float zerodm = sh[0];

    for (int chan = tid; chan < nchan; chan += blockDim.x) {
        size_t idx = (size_t)sample * nchan + chan;
        if (zap_mask == nullptr || zap_mask[chan] == 0) {
            float bp = (bandpass != nullptr) ? bandpass[chan] : 0.0f;
            float wt = (chanwts != nullptr) ? chanwts[chan] : 1.0f;
            data[idx] = data[idx] - wt * zerodm + bp;
        }
    }
}

void launch_zerodm_weighted(
    float* d_data,
    const float* d_bandpass,
    const float* d_chanwts,
    const int* d_zap_mask,
    int nsamp,
    int nchan,
    cudaStream_t stream
) {
    dim3 grid(nsamp);
    dim3 block(256);
    zerodm_weighted_kernel<<<grid, block, 0, stream>>>(d_data, d_bandpass, d_chanwts, d_zap_mask, nsamp, nchan);
}

// ==================== Transpose Kernel ====================

__global__ void transposeDiagonal_kernel(
    const float* __restrict__ idata,
    float* __restrict__ odata,
    int width,   // input columns (nchan)
    int height,  // input rows (nsamp)
    size_t output_pitch
) {
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    int blockIdx_x, blockIdx_y;
    int bid = blockIdx.x + gridDim.x * blockIdx.y;
    blockIdx_y = bid % gridDim.y;
    blockIdx_x = ((bid / gridDim.y) + blockIdx_y) % gridDim.x;

    int xIndex = blockIdx_x * TILE_DIM + threadIdx.x;
    int yIndex = blockIdx_y * TILE_DIM + threadIdx.y;

    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
        int cur_y = yIndex + i;
        if (xIndex < width && cur_y < height) {
            tile[threadIdx.y + i][threadIdx.x] = idata[(size_t)cur_y * width + xIndex];
        }
    }
    __syncthreads();

    xIndex = blockIdx_y * TILE_DIM + threadIdx.x;
    yIndex = blockIdx_x * TILE_DIM + threadIdx.y;

    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
        int cur_y = yIndex + i;
        if (xIndex < height && cur_y < width) {
            odata[(size_t)cur_y * output_pitch + xIndex] = tile[threadIdx.x][threadIdx.y + i];
        }
    }
}

void launch_transpose(
    const float* d_in,
    float* d_out,
    int width,   // input columns (nchan)
    int height,  // input rows (nsamp)
    cudaStream_t stream,
    size_t output_pitch
) {
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM, (height + TILE_DIM - 1) / TILE_DIM);
    dim3 block(TILE_DIM, BLOCK_ROWS);
    transposeDiagonal_kernel<<<grid, block, 0, stream>>>(
        d_in, d_out, width, height, output_pitch ? output_pitch : height);
}

__global__ void preprocess_stokes_kernel(float* data, const uint8_t* valid,
    const int* zap, const uint8_t* iqrm, bool zerodm, int nsamp, int nchan) {
    int t = blockIdx.x;
    if (t >= nsamp) return;
    __shared__ double sums[256];
    __shared__ int counts[256];
    int tid = threadIdx.x;
    double sum = 0.; int count = 0;
    for (int ch = tid; ch < nchan; ch += blockDim.x) {
        size_t i = (size_t)t * nchan + ch;
        bool good = (!valid || valid[i]) && (!zap || !zap[ch]) && (!iqrm || !iqrm[ch]);
        if (good) { sum += data[i]; count++; }
    }
    sums[tid] = sum; counts[tid] = count;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (tid < step) { sums[tid] += sums[tid + step]; counts[tid] += counts[tid + step]; }
        __syncthreads();
    }
    float mean = (zerodm && counts[0]) ? (float)(sums[0] / counts[0]) : 0.f;
    for (int ch = tid; ch < nchan; ch += blockDim.x) {
        size_t i = (size_t)t * nchan + ch;
        bool good = (!valid || valid[i]) && (!zap || !zap[ch]) && (!iqrm || !iqrm[ch]);
        data[i] = good ? data[i] - mean : 0.f;
    }
}
void launch_preprocess_stokes(float* data, const uint8_t* valid, const int* zap,
    const uint8_t* iqrm, bool zerodm, int nsamp, int nchan, cudaStream_t stream) {
    if (nsamp <= 0 || nchan <= 0) return;
    preprocess_stokes_kernel<<<nsamp, 256, 0, stream>>>(data, valid, zap, iqrm, zerodm, nsamp, nchan);
    CUDA_CHECK(cudaGetLastError());
}
