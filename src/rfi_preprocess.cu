#include "rfi_preprocess.h"
#include "native_rfi_cache.h"
#include "cuda_common.cuh"
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cufft.h>
#include <math_constants.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <climits>
#include <chrono>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void fft_check(cufftResult e) {
    if (e != CUFFT_SUCCESS) throw std::runtime_error("RFI cuFFT failure " + std::to_string(e));
}
__device__ float sum_block(float value) {
    __shared__ float partial[256];
    int tid = threadIdx.x;
    partial[tid] = value; __syncthreads();
    for (int s=128; s; s/=2) {
        if (tid<s) partial[tid] += partial[tid+s];
        __syncthreads();
    }
    float result=partial[0]; __syncthreads();
    return result;
}
/* Calculate the four time-domain statistics on contiguous channel data.
   Keep the original 256-thread summation order for each channel, including
   the 1024-sample blocks in the lag-one autocorrelation. */
__global__ void statistics(const float* tile, int nt, int nc, int first, float* stats) {
    int c=blockIdx.x, tid=threadIdx.x;
    const float* x = tile + size_t(c) * nt;
    float sum=0;
    for (int t=tid;t<nt;t+=256) sum+=x[t];
    float mean=sum_block(sum)/nt;
    sum=0;
    for (int t=tid;t<nt;t+=256) { float a=x[t]-mean;sum+=a*a; }
    float std=sqrtf(sum_block(sum)/nt);
    if (std==0) std=1;
    sum=0;
    for (int t=tid;t<nt;t+=256) { float z=(x[t]-mean)/std;float zz=z*z;sum+=zz*zz; }
    float kurt=fabsf(sum_block(sum)/nt-3.f);
    // Match GULP's raw-moment ACF expression, including its 1024-row tiling.
    float prod=0,prev=0,next=0;
    for (int base=0;base<nt-1;base+=1024) {
        float a=0,b=0,d=0;
        for (int t=base+tid;t<min(nt-1,base+1024);t+=256) {
            float p=x[t],q=x[t+1];
            a+=p*q;b+=p;d+=q;
        }
        prod+=sum_block(a);prev+=sum_block(b);next+=sum_block(d);
    }
    float acf=fabsf((prod-mean*(prev+next)+(nt-1)*mean*mean)/(nt*std*std));
    if (!isfinite(acf)) acf=0;
    c += first;
    if (!tid) { stats[c]=mean;stats[nc+c]=std;stats[2*nc+c]=acf;stats[4*nc+c]=kurt; }
}
__global__ void time_means(const float* x,int nt,int nc,float* means) {
    int t=blockIdx.x;float sum=0;
    for (int c=threadIdx.x;c<nc;c+=256) sum+=x[size_t(t)*nc+c];
    sum=sum_block(sum);
    if (!threadIdx.x) means[t]=sum/nc;
}
__global__ void channel_means(const float* x,int nt,int nc,float* means) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=nc)return;
    float sum=0;
    for(int t=0;t<nt;++t)sum+=x[size_t(t)*nc+c];
    means[c]=sum/nt;
}
/* Transpose only the current frequency tile. Both global-memory accesses
   are contiguous within a warp, and the extra shared column avoids bank
   conflicts. The residual uses the original time-dependent mean. */
template <bool RESIDUAL>
__global__ void channel_tile(const float* x, float* y, const float* means,
                             int nt, int nc, int first, int count) {
    __shared__ float block[32][33];
    const unsigned numtiles=(count+31)/32;
    const unsigned ct=blockIdx.x%numtiles, tt=blockIdx.x/numtiles;
    int c = ct * 32 + threadIdx.x;
    int t = tt * 32 + threadIdx.y;
    for (int ii=0; ii<32; ii+=8)
        if (c<count && t+ii<nt)
            block[threadIdx.y+ii][threadIdx.x] =
                x[size_t(t+ii)*nc+first+c] - (RESIDUAL ? means[t+ii] : 0.f);
    __syncthreads();
    c = ct * 32 + threadIdx.y;
    t = tt * 32 + threadIdx.x;
    for (int ii=0; ii<32; ii+=8)
        if (c+ii<count && t<nt)
            y[size_t(c+ii)*nt+t] = block[threadIdx.x][threadIdx.y+ii];
}

/* Decode an uncalibrated SIGPROC intensity stream at the computation
   boundary. Packed channel groups are least-significant first, as in
   RawReader. In particular, there is no offset in the four-bit codes. */
template <int NBITS, bool SIGNED = false>
__device__ float decode_filterbank(const uint8_t* raw, size_t ii) {
    if constexpr (NBITS < 8)
        return float((raw[ii/(8/NBITS)] >> ((ii%(8/NBITS))*NBITS)) & ((1<<NBITS)-1));
    else if constexpr (NBITS == 8)
        return SIGNED ? float(reinterpret_cast<const int8_t*>(raw)[ii]) : float(raw[ii]);
    else if constexpr (NBITS == 16)
        return SIGNED ? float(reinterpret_cast<const int16_t*>(raw)[ii]) :
                           float(reinterpret_cast<const uint16_t*>(raw)[ii]);
    else
        return reinterpret_cast<const float*>(raw)[ii];
}
template <int NBITS, bool SIGNED = false>
__global__ void unpack_filterbank(const uint8_t* raw, float* out, size_t total) {
    const size_t ii = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (ii < total) out[ii] = decode_filterbank<NBITS,SIGNED>(raw,ii);
}

/* The host prepares the original FP32 coefficients for each SUBINT. Do
   not contract multiplications and additions: match RawReader's rounding
   before IQRM, Zero-DM and folding. Only AA/BB contribute for AABBCRCI. */
__device__ float decode_fits_u8(const uint8_t* raw, const float* coeff,
                                FitsU8Layout layout, size_t t, int ch) {
    const size_t nc = layout.nchans;
    const size_t row = (unsigned(t) + unsigned(layout.first_sample)) / unsigned(layout.nsblk);
    const float* cal = coeff + row * 4 * nc;
    if (!(cal[3 * nc + ch] > 0.f)) return 0.f;
    const uint8_t* sample = raw + t * layout.npol * nc + ch;
    float value = __fmul_rn(float(sample[0]), cal[ch]);
    if (layout.planes == 2)
        value = __fadd_rn(value, __fmul_rn(float(sample[nc]), cal[nc + ch]));
    return __fadd_rn(value, cal[2 * nc + ch]);
}

__global__ void unpack_fits_u8(const uint8_t* raw, const float* coeff, float* out,
                               FitsU8Layout layout, size_t nt, int* invalid) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= layout.nchans) return;
    for (size_t t = blockIdx.y; t < nt; t += gridDim.y) {
        const float value = decode_fits_u8(raw, coeff, layout, t, ch);
        if (!isfinite(value)) atomicExch(invalid, 1);
        out[t * layout.nchans + ch] = value;
    }
}
__global__ void fft_peaks(const cufftComplex* fft,const float* stats,float* out,int nt,int nc,int first) {
    if(nt/2<=15) {if(!threadIdx.x)out[first+blockIdx.x]=0;return;}
    int c=blockIdx.x, nf=nt/2+1;float peak=0;
    for (int f=threadIdx.x+5;f<nt/2;f+=256) {
        cufftComplex v=fft[size_t(c)*nf+f];peak=fmaxf(peak,v.x*v.x+v.y*v.y);
    }
    __shared__ float buf[256];buf[threadIdx.x]=peak;__syncthreads();
    for(int s=128;s;s/=2){if(threadIdx.x<s)buf[threadIdx.x]=fmaxf(buf[threadIdx.x],buf[threadIdx.x+s]);__syncthreads();}
    if(!threadIdx.x) {float sd=stats[nc+first+c];out[first+c]=(nt/2>15)?buf[0]/(nt*sd*sd):0;}
}
__global__ void top_summary(const float* sorted,float* top,int nt,int count) {
    int c=blockIdx.x, k=max(1,int(ceil(.01*nt)));float sum=0;
    for(int t=nt-k+threadIdx.x;t<nt;t+=256) sum+=sorted[size_t(c)*nt+t];
    sum=sum_block(sum);
    if(!threadIdx.x) top[c]=sum/k-sorted[size_t(c)*nt+nt/2];
}
/* The sorted residuals form two sorted lists of absolute deviations
   about the upper median: the lower half in reverse order and the upper
   half in forward order. Find a rank by partitioning the two lists,
   without sorting or approximating the deviations. */
__device__ float deviation_at_rank(const float* x, int nt, int rank) {
    const int mid=nt/2, nright=nt-mid, need=rank+1;
    const float center=x[mid];
    int lo=max(0,need-nright), hi=min(need,mid);
    while(lo<=hi) {
        const int left=lo+(hi-lo)/2, right=need-left;
        const float a=left ? fabsf(x[mid-left]-center) : -CUDART_INF_F;
        const float b=right ? fabsf(x[mid+right-1]-center) : -CUDART_INF_F;
        const float anext=left<mid ? fabsf(x[mid-left-1]-center) : CUDART_INF_F;
        const float bnext=right<nright ? fabsf(x[mid+right]-center) : CUDART_INF_F;
        if(a>bnext) hi=left-1;
        else if(b>anext) lo=left+1;
        else return fmaxf(a,b);
    }
    return CUDART_NAN_F;
}

/* Retain the original upper-median residual center and the average of
   the two central absolute-deviation ranks for even-length blocks. */
__global__ void top_normalize(const float* sorted, const float* top, float* out,
                              int nt, int first, int count) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=count) return;
    const float* x=sorted+size_t(c)*nt;
    const float a=deviation_at_rank(x,nt,(nt-1)/2);
    const float b=nt%2 ? a : deviation_at_rank(x,nt,nt/2);
    const float med=(a+b)*.5f;
    out[first+c]=top[c]/fmaxf(1.4826f*med,1.e-6f);
}
__global__ void fill_and_zerodm(float* x,const uint8_t* mask,int nt,int nc,float replace,float bandpass,bool zerodm,
                               float* saved_mean) {
    int t=blockIdx.x;float sum=0;
    for(int c=threadIdx.x;c<nc;c+=256) {
        size_t i=size_t(t)*nc+c;
        // DAT_WTS has already been applied by RawReader. As in GULP,
        // zero-weight samples remain data zeros unless the channel is masked.
        float v=mask[c]?replace:x[i];
        x[i]=v;sum+=v;
    }
    float mean=sum_block(sum)/nc;
    if (saved_mean && !threadIdx.x) saved_mean[t]=mean;
    if(zerodm) for(int c=threadIdx.x;c<nc;c+=256) {size_t i=size_t(t)*nc+c;x[i]=x[i]-mean+bandpass;}
}

/* Combine channel masks without changing the individual detector masks. */
__global__ void union_channel_masks(const uint8_t* a, const uint8_t* b,
                                    int numchan, uint8_t* mask) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii < numchan) mask[ii] = a[ii] || b[ii];
}

/* Retain the cumulative GULP mask in chronological order. The 70 percent
   online mask is distinct from the final 90 percent zap-channel list. */
__global__ void update_channel_mask(const uint8_t* detector, const uint8_t* zap,
                                    size_t* counts, uint8_t* permanent,
                                    size_t numint, int numchan, uint8_t* mask) {
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= numchan) return;
    counts[ii] += detector[ii];
    if (double(counts[ii]) / double(numint) >= .7) permanent[ii] = 1;
    mask[ii] = zap[ii] || detector[ii] || permanent[ii];
}
}

struct RfiPreprocessor::Impl {
    int nc;size_t capacity,segments=0;
    int tile_count=64;
    bool iqrm,zerodm;float bandpass=0,replace=0;
    bool have_bandpass=false;
    std::vector<uint8_t> detector,applied;
    std::vector<float> saved_mean;
    std::unique_ptr<IqrmWorkspace> iqrm_workspace;
    float *data=nullptr,*stats=nullptr,*time_mean=nullptr,*tile=nullptr,*sorted=nullptr,*top=nullptr;
    uint8_t* native_data=nullptr;
    size_t native_bytes=0;
    float* fits_coeff=nullptr;
    size_t fits_coeff_count=0;
    int* fits_invalid=nullptr;
    float* replacement=nullptr;
    uint8_t *mask=nullptr,*zap=nullptr,*detector_mask=nullptr,*excluded=nullptr,
            *stat_mask=nullptr,*permanent=nullptr;
    size_t* counts=nullptr;
    cufftComplex* fft=nullptr;int* offsets=nullptr;void* temp=nullptr;size_t temp_bytes=0;
    cufftHandle plan=0;int planned_nt=0,planned_count=0,offset_nt=0;
    ~Impl() {
        if(plan)cufftDestroy(plan);
        for(void* p:{(void*)data,(void*)stats,(void*)time_mean,(void*)tile,(void*)sorted,(void*)top,
                    (void*)mask,(void*)zap,(void*)detector_mask,(void*)excluded,(void*)stat_mask,
                    (void*)permanent,(void*)counts,(void*)replacement,(void*)fft,(void*)offsets,
                    (void*)native_data,(void*)fits_coeff,(void*)fits_invalid,temp})
            if(p)cudaFree(p);
    }
    void sort(int nt,int count) {
        size_t required=0;
        check(cub::DeviceSegmentedRadixSort::SortKeys(nullptr,required,tile,sorted,nt*count,count,offsets,offsets+1));
        if(required>temp_bytes){if(temp)check(cudaFree(temp));temp=nullptr;check(cudaMalloc(&temp,required));temp_bytes=required;}
        check(cub::DeviceSegmentedRadixSort::SortKeys(temp,temp_bytes,tile,sorted,nt*count,count,offsets,offsets+1));
    }
    void detect(size_t nt) {
        /* All channel tiles use the same segment boundaries, including
           the prefix for the tail tile. */
        if(offset_nt!=int(nt)) {
            std::vector<int> off(tile_count+1);
            for(int i=0;i<=tile_count;++i)off[i]=i*int(nt);
            check(cudaMemcpy(offsets,off.data(),off.size()*sizeof(int),cudaMemcpyHostToDevice));
            offset_nt=int(nt);
        }
        time_means<<<nt,256>>>(data,int(nt),nc,time_mean);
        for(int first=0;first<nc;first+=tile_count) {
            int count=std::min(tile_count,nc-first),n=int(nt);
            const dim3 tile_grid(((count+31)/32)*((n+31)/32)), tile_block(32,8);
            channel_tile<false><<<tile_grid,tile_block>>>(data,tile,time_mean,n,nc,first,count);
            statistics<<<count,256>>>(tile,n,nc,first,stats);
            if(n/2>15) {
                if(planned_nt!=n || planned_count!=count) {
                    if(plan)fft_check(cufftDestroy(plan));plan=0;
                    int dim[]={n};fft_check(cufftPlanMany(&plan,1,dim,nullptr,1,n,nullptr,1,n/2+1,CUFFT_R2C,count));
                    planned_nt=n;planned_count=count;
                }
                fft_check(cufftExecR2C(plan,tile,fft));
            }
            fft_peaks<<<count,256>>>(fft,stats,stats+3*nc,n,nc,first);
            channel_tile<true><<<tile_grid,tile_block>>>(data,tile,time_mean,n,nc,first,count);
            sort(n,count);
            top_summary<<<count,256>>>(sorted,top,n,count);
            top_normalize<<<(count+255)/256,256>>>(sorted,top,stats+5*nc,n,first,count);
        }
        check(cudaGetLastError());
    }
};

RfiPreprocessor::RfiPreprocessor(int nc,size_t capacity,const IqrmConfig& config,const std::vector<int>& zap,bool iqrm,bool zerodm,
                                 bool record_mean):impl_(new Impl) {
    auto& p=*impl_;p.nc=nc;p.capacity=capacity;p.iqrm=iqrm;p.zerodm=zerodm;
    if(nc<1 || capacity<1 || zap.size()!=size_t(nc) || capacity>size_t(INT_MAX/64)) throw std::invalid_argument("Invalid RFI workspace dimensions");
    p.detector.resize(nc);p.applied.resize(nc);
    if (record_mean && zerodm) p.saved_mean.resize(capacity);
    check(cudaMalloc(&p.data,capacity*nc*sizeof(float)));check(cudaMalloc(&p.mask,nc));
    check(cudaMalloc(&p.stats,6*nc*sizeof(float)));check(cudaMalloc(&p.time_mean,capacity*sizeof(float)));
    check(cudaMalloc(&p.zap,nc));check(cudaMalloc(&p.detector_mask,nc));
    check(cudaMalloc(&p.excluded,nc));check(cudaMalloc(&p.stat_mask,nc));
    check(cudaMalloc(&p.permanent,nc));check(cudaMalloc(&p.counts,nc*sizeof(size_t)));
    check(cudaMalloc(&p.replacement,sizeof(float)));
    const std::vector<uint8_t> zap_bytes(zap.begin(),zap.end());
    check(cudaMemcpy(p.zap,zap_bytes.data(),nc,cudaMemcpyHostToDevice));
    check(cudaMemset(p.permanent,0,nc));check(cudaMemset(p.counts,0,nc*sizeof(size_t)));
    p.iqrm_workspace=std::make_unique<IqrmWorkspace>(nc,config);
    if(iqrm) {
        /* Larger frequency batches reduce the number of FFT/sort launches
           on Ampere. Keep the established workspace size on earlier GPUs. */
        int device;
        cudaDeviceProp prop;
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&prop,device));
        p.tile_count=std::min({nc, prop.major==8 && prop.minor==6 ? 256 : 64,
                               int(INT_MAX/capacity)});
        size_t width=p.tile_count;
        check(cudaMalloc(&p.tile,capacity*width*sizeof(float)));check(cudaMalloc(&p.sorted,capacity*width*sizeof(float)));
        check(cudaMalloc(&p.fft,(capacity/2+1)*width*sizeof(cufftComplex)));check(cudaMalloc(&p.top,width*sizeof(float)));
        check(cudaMalloc(&p.offsets,(width+1)*sizeof(int)));
    }
}
RfiPreprocessor::~RfiPreprocessor()=default;
const std::vector<uint8_t>& RfiPreprocessor::detector_mask() const{return impl_->detector;}
const std::vector<uint8_t>& RfiPreprocessor::applied_mask() const{return impl_->applied;}
float RfiPreprocessor::replacement() const{return impl_->replace;}
float RfiPreprocessor::baseline() const{return impl_->bandpass;}
const float* RfiPreprocessor::recorded_means() const {
    return impl_->saved_mean.empty() ? nullptr : impl_->saved_mean.data();
}
std::vector<double> RfiPreprocessor::detector_fractions() const {
    std::vector<double> result(impl_->nc);
    if (impl_->segments) {
        std::vector<size_t> counts(impl_->nc);
        check(cudaMemcpy(counts.data(),impl_->counts,counts.size()*sizeof(size_t),cudaMemcpyDeviceToHost));
        for (int c=0;c<impl_->nc;++c) result[c]=double(counts[c])/impl_->segments;
    }
    return result;
}
void RfiPreprocessor::process(float* values,size_t nt,float* transposed,size_t pitch) {
    auto& p=*impl_;
    if(nt<1 || nt>p.capacity)throw std::invalid_argument("Invalid RFI block length");
    check(cudaMemcpy(p.data,values,nt*p.nc*sizeof(float),cudaMemcpyHostToDevice));
    process_loaded(values,nt,transposed,pitch);
}

/* The uncalibrated SIGPROC integer buffer is never expanded on the host. */
void RfiPreprocessor::process_native(const uint8_t* values, size_t nt, int nbits,
                                     bool signed_samples, float* output,
                                     float* transposed, size_t pitch) {
    auto& p=*impl_;
    if(nt<1 || nt>p.capacity)throw std::invalid_argument("Invalid RFI block length");
    const size_t bytes=p.capacity*p.nc*nbits/8, total=nt*p.nc;
    if (bytes>p.native_bytes) {
        if (p.native_data) check(cudaFree(p.native_data));
        p.native_data=nullptr;
        check(cudaMalloc(&p.native_data,bytes));
        p.native_bytes=bytes;
    }
    check(cudaMemcpy(p.native_data,values,total*nbits/8,cudaMemcpyHostToDevice));
    const unsigned blocks=(total+255)/256;
    switch(nbits) {
    case 1: unpack_filterbank<1><<<blocks,256>>>(p.native_data,p.data,total); break;
    case 2: unpack_filterbank<2><<<blocks,256>>>(p.native_data,p.data,total); break;
    case 4: unpack_filterbank<4><<<blocks,256>>>(p.native_data,p.data,total); break;
    case 8:
        if(signed_samples) unpack_filterbank<8,true><<<blocks,256>>>(p.native_data,p.data,total);
        else unpack_filterbank<8><<<blocks,256>>>(p.native_data,p.data,total);
        break;
    case 16:
        if(signed_samples) unpack_filterbank<16,true><<<blocks,256>>>(p.native_data,p.data,total);
        else unpack_filterbank<16><<<blocks,256>>>(p.native_data,p.data,total);
        break;
    default: throw std::invalid_argument("Unsupported native filterbank bit depth");
    }
    check(cudaGetLastError());
    process_loaded(output,nt,transposed,pitch);
}

void RfiPreprocessor::process_fits_u8(const uint8_t* values, size_t nt, const FitsU8Layout& layout,
                                    const std::vector<float>& coefficients, float* output,
                                    float* transposed, size_t pitch) {
    auto& p=*impl_;
    if(nt<1 || nt>p.capacity) throw std::invalid_argument("Invalid RFI block length");
    const size_t total=nt*p.nc, bytes=p.capacity*p.nc*layout.npol;
    if (bytes>p.native_bytes) {
        if (p.native_data) check(cudaFree(p.native_data));
        p.native_data=nullptr;
        check(cudaMalloc(&p.native_data,bytes));
        p.native_bytes=bytes;
    }
    if (coefficients.size()>p.fits_coeff_count) {
        if (p.fits_coeff) check(cudaFree(p.fits_coeff));
        p.fits_coeff=nullptr;
        check(cudaMalloc(&p.fits_coeff,coefficients.size()*sizeof(float)));
        p.fits_coeff_count=coefficients.size();
    }
    if (!p.fits_invalid) check(cudaMalloc(&p.fits_invalid,sizeof(int)));
    check(cudaMemcpy(p.native_data,values,total*layout.npol,cudaMemcpyHostToDevice));
    check(cudaMemcpy(p.fits_coeff,coefficients.data(),coefficients.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaMemset(p.fits_invalid,0,sizeof(int)));
    const dim3 grid((p.nc+255)/256, std::min(nt,size_t(65535)));
    unpack_fits_u8<<<grid,256>>>(p.native_data,p.fits_coeff,p.data,layout,nt,p.fits_invalid);
    check(cudaGetLastError());
    int invalid=0;
    check(cudaMemcpy(&invalid,p.fits_invalid,sizeof(int),cudaMemcpyDeviceToHost));
    if (invalid) throw std::runtime_error("Nonfinite calibrated intensity");
    process_loaded(output,nt,transposed,pitch);
}

void RfiPreprocessor::process_loaded(float* values,size_t nt,float* transposed,size_t pitch) {
    auto& p=*impl_;int nc=p.nc;
    const int blocks=(nc+255)/256;
    auto& workspace=*p.iqrm_workspace;
    if (p.iqrm) {
        p.detect(nt);

        /* First exclude the strong mean outliers and known zap channels
           from every IQRM statistic. Do not let them cast votes. */
        workspace.flag_outliers(p.stats,p.zap,3.5,p.detector_mask);
        union_channel_masks<<<blocks,256>>>(p.zap,p.detector_mask,nc,p.excluded);
        for (int s=0;s<6;++s) {
            workspace.run_stat(p.stats+size_t(s)*nc,p.excluded,p.stat_mask);
            union_channel_masks<<<blocks,256>>>(p.detector_mask,p.stat_mask,nc,p.detector_mask);
        }

        /* Repeat the mean test after excluding the IQRM detections to
           catch the weaker wings of strong interference. */
        union_channel_masks<<<blocks,256>>>(p.zap,p.detector_mask,nc,p.excluded);
        workspace.flag_outliers(p.stats,p.excluded,5.0,p.stat_mask);
        union_channel_masks<<<blocks,256>>>(p.detector_mask,p.stat_mask,nc,p.detector_mask);
    } else {
        check(cudaMemset(p.detector_mask,0,nc));
    }
    ++p.segments;
    update_channel_mask<<<blocks,256>>>(p.detector_mask,p.zap,p.counts,p.permanent,
                                       p.segments,nc,p.mask);

    /* Keep GULP's serial channel means for the replacement statistic. This
       is not the parallel mean used in the RFI detector. */
    channel_means<<<blocks,256>>>(p.data,int(nt),nc,p.stats);
    workspace.masked_median(p.stats,p.mask,p.replacement);

    /* Only the two channel masks and the replacement scalar are returned
       to the host for metadata and diagnostics, not the six statistics. */
    check(cudaMemcpy(p.detector.data(),p.detector_mask,nc,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(p.applied.data(),p.mask,nc,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&p.replace,p.replacement,sizeof(float),cudaMemcpyDeviceToHost));
    if(!std::isfinite(p.replace))throw std::runtime_error("Cannot estimate replacement value: no finite unmasked channels");
    if(!p.have_bandpass){p.bandpass=p.replace;p.have_bandpass=true;}
    /* The temporary detector time means are no longer needed here. Reuse
       that GPU workspace to record the actual post-fill mean (one float
       per time sample), keeping resident cleaned spectra on the GPU. */
    fill_and_zerodm<<<nt,256>>>(p.data,p.mask,int(nt),nc,p.replace,p.bandpass,p.zerodm,
                                p.saved_mean.empty() ? nullptr : p.time_mean);
    check(cudaGetLastError());
    if (!p.saved_mean.empty())
        check(cudaMemcpy(p.saved_mean.data(),p.time_mean,nt*sizeof(float),cudaMemcpyDeviceToHost));
    if (transposed) {
        launch_transpose(p.data, transposed, nc, int(nt), 0, pitch);
        check(cudaGetLastError());
    } else {
        check(cudaMemcpy(values,p.data,nt*nc*sizeof(float),cudaMemcpyDeviceToHost));
    }
}

RfiGulpReader::RfiGulpReader(const ObsHeader& header,size_t gulp,const IqrmConfig& config,const std::vector<int>& zap,bool iqrm,bool zerodm,
                             RawSink sink,size_t sink_gulps,NativeRfiCacheWriter* writer):
    nchan_(header.nchans),gulp_(gulp),nsamples_(header.nsamples),sink_gulps_(sink_gulps),
    reader_(header,gulp,0,writer),processor_(header.nchans,gulp,config,zap,iqrm,zerodm,writer!=nullptr),
    sink_(std::move(sink)),writer_(writer),nbits_(header.nbits),signed_samples_(header.signed_samples),
    native_input_(false),fits_u8_input_(false),calibrated_prefetch_(false),timing_(false) {
    if(!reader_.open())throw std::runtime_error("Cannot open RFI input reader");
    const char* native_setting=std::getenv("PISCES_RFI_NATIVE_INPUT");
    const char* calibrated_setting=std::getenv("PISCES_RFI_CALIBRATED_PREFETCH");
    const char* timing_setting=std::getenv("RFI_TIMING_DEBUG");
    timing_=timing_setting && std::atoi(timing_setting)!=0;
    /* Keep the native width for integer FILTERBANK and unsigned 8-bit
       PSRFITS. Raw sinks still require calibrated host samples. */
    native_input_=(!native_setting || std::atoi(native_setting)!=0) && !sink_ &&
        header.file_type==FileType::FILTERBANK && header.npol==1 &&
        header.nbits<=16 && header.zero_offset==0;
    fits_u8_input_=(!native_setting || std::atoi(native_setting)!=0) && !sink_ && reader_.supports_fits_u8();
    if (fits_u8_input_) std::cout << "PSRFITS: GPU uint8 polarization and calibration\n";
    /* Calibrated PSRFITS and float inputs can also read ahead when their
       cleaned output stays on the GPU. The reader retains all calibration. */
    calibrated_prefetch_=(!calibrated_setting || std::atoi(calibrated_setting)!=0) && !sink_;
    if(sink_) valid_.resize(gulp*header.nchans);
}

RfiGulpReader::~RfiGulpReader() {
    /* A read-ahead operation may still be in flight on early termination.
       Finish it before releasing the file descriptor or pinned buffers. */
    if(input_prefetch_.valid()) input_prefetch_.wait();
    const bool buffered=input_host_[0]!=nullptr;
    for(auto* ptr:input_host_) if(ptr) cudaFreeHost(ptr);
    if(timing_)
        std::cout << "[rfi_timing] gulps=" << next_ << " native=" << native_input_ << " fits_u8=" << fits_u8_input_
                  << " read_ahead=" << buffered
                  << " read_s=" << read_seconds_ << " read_wait_s=" << read_wait_seconds_
                  << " process_s=" << process_seconds_ << '\n';
}

bool RfiGulpReader::read_input(size_t index) {
    const auto begin=std::chrono::steady_clock::now();
    const int slot=index%2;
    const bool ok=fits_u8_input_ ? reader_.read_fits_u8_gulp(index,input_host_[slot],fits_coeff_[slot]) :
        native_input_ ? reader_.read_gulp(index,input_host_[slot]) :
        reader_.read_stokes_gulp(index,reinterpret_cast<float*>(input_host_[slot]));
    if(timing_) read_seconds_+=std::chrono::duration<double>(
        std::chrono::steady_clock::now()-begin).count();
    return ok;
}

bool RfiGulpReader::read_next(float* transposed, size_t pitch, size_t ring_samples) {
    using Clock=std::chrono::steady_clock;
    const auto span = reader_.get_span(next_);
    const auto read_start=Clock::now();
    const bool buffered=native_input_ || fits_u8_input_ || (transposed && calibrated_prefetch_);
    if(buffered) {
        if(!input_host_[0]) {
            const size_t bytes=gulp_*((native_input_ || fits_u8_input_) ? reader_.get_raw_bytes_per_sample() :
                                      size_t(nchan_)*sizeof(float));
            check(cudaHostAlloc(&input_host_[0],bytes,cudaHostAllocDefault));
            check(cudaHostAlloc(&input_host_[1],bytes,cudaHostAllocDefault));
        }
        if(!(input_prefetch_.valid() ? input_prefetch_.get() : read_input(next_))) return false;
        /* Overlap the next sequential disk read with the current GPU
           calculation. Only the alternate pinned slot is writable. */
        if(next_+1<reader_.get_total_gulps())
            input_prefetch_=std::async(std::launch::async,[this,index=next_+1] {
                return read_input(index);
            });
        if(!transposed) raw_.resize(span.valid_samples*nchan_);
    } else {
        raw_.resize(span.valid_samples*nchan_);
        if(!reader_.read_stokes_gulp(next_,raw_.data(),sink_ ? valid_.data() : nullptr)) return false;
        if(sink_ && next_<sink_gulps_) sink_(raw_.data(),valid_.data(),raw_.size());
    }
    const double read_time=std::chrono::duration<double>(Clock::now()-read_start).count();
    if(timing_) {
        read_wait_seconds_+=read_time;
        if(!buffered) read_seconds_+=read_time;
    }
    const auto process_start=Clock::now();
    if (transposed) {
        const size_t offset = ring_samples ? span.sample_start % ring_samples : span.sample_start;
        float* destination = transposed + offset;
        if(fits_u8_input_)
            processor_.process_fits_u8(input_host_[next_%2],span.valid_samples,reader_.fits_u8_layout(next_),
                                       fits_coeff_[next_%2],nullptr,destination,pitch);
        else if(native_input_)
            processor_.process_native(input_host_[next_%2],span.valid_samples,nbits_,
                                      signed_samples_,nullptr,destination,pitch);
        else
            processor_.process(buffered ? reinterpret_cast<float*>(input_host_[next_%2]) : raw_.data(),
                               span.valid_samples,destination,pitch);
        /* Mirroring gives the search kernel contiguous time access even
           when its lookahead crosses the circular buffer's end. */
        if (ring_samples)
            check(cudaMemcpy2DAsync(destination + ring_samples, pitch * sizeof(float),
                                   destination, pitch * sizeof(float),
                                   span.valid_samples * sizeof(float), nchan_,
                                   cudaMemcpyDeviceToDevice));
    } else {
        if(fits_u8_input_)
            processor_.process_fits_u8(input_host_[next_%2],span.valid_samples,reader_.fits_u8_layout(next_),
                                       fits_coeff_[next_%2],raw_.data());
        else if(native_input_)
            processor_.process_native(input_host_[next_%2],span.valid_samples,nbits_,
                                      signed_samples_,raw_.data());
        else
            processor_.process(raw_.data(),span.valid_samples);
        blocks_.push_back({span.sample_start, std::move(raw_)});
    }
    if (writer_)
        writer_->record_rfi(next_,processor_.applied_mask().data(),processor_.replacement(),
                            processor_.baseline(),processor_.recorded_means(),span.valid_samples);
    if(timing_) process_seconds_+=std::chrono::duration<double>(Clock::now()-process_start).count();
    ++next_;
    return true;
}

bool RfiGulpReader::prepare_resident(size_t end, float* transposed, size_t pitch, size_t ring_samples) {
    const size_t previous = next_;
    end = std::min(end, nsamples_);
    while (next_ * gulp_ < end)
        if (!read_next(transposed, pitch, ring_samples)) return false;
    // Publish only after the default stream has written all requested samples.
    if (next_ != previous) check(cudaStreamSynchronize(0));
    return true;
}

bool RfiGulpReader::read(size_t g,size_t padded,float* output,uint8_t* valid) {
    size_t start=g*gulp_,end=std::min(nsamples_,start+padded);
    while(!blocks_.empty() && blocks_.front().start+blocks_.front().values.size()/nchan_<=start) {
        if (raw_.empty()) raw_ = std::move(blocks_.front().values);
        blocks_.pop_front();
    }
    while (next_ * gulp_ < end)
        if (!read_next()) return false;
    size_t copied=0;
    for(const auto& block:blocks_) {
        size_t block_end=block.start+block.values.size()/nchan_;
        size_t lo=std::max(start,block.start),hi=std::min(end,block_end);
        if(hi<=lo)continue;
        std::copy_n(block.values.data()+(lo-block.start)*nchan_,(hi-lo)*nchan_,output+(lo-start)*nchan_);
        copied+=hi-lo;
    }
    if(copied!=end-start)return false;
    // GULP reflects the current cleaned gulp when the observation ends. The
    // missing remainder of a short final gulp and its delay pad reflect separately.
    size_t current=std::min(gulp_,nsamples_-start);
    for(size_t t=copied;t<padded;++t) {
        size_t source;
        if(t<gulp_)source=current-1-(t-current)%current;
        else {size_t reflected=(t-std::max(copied,gulp_))%gulp_;source=gulp_-1-reflected;}
        std::copy_n(output+source*nchan_,nchan_,output+t*nchan_);
    }
    if(valid)std::fill_n(valid,padded*nchan_,uint8_t(1));
    return true;
}

std::vector<double> RfiGulpReader::detector_fractions() const {
    return processor_.detector_fractions();
}

namespace {
/* Resolve the source row of the folded span before replaying RFI. The
   final partial gulp and its dispersion lookahead are reflected separately,
   as in RfiGulpReader::read(). Never store synthetic tail samples in RAM. */
__device__ int cached_source_row(int t, int copied, int gulp, bool preprocess) {
    if (t < copied) return t;
    if (!preprocess) return -1;
    const int valid = min(copied, gulp);
    int source = t < gulp ? t : gulp - 1 - (t-max(copied, gulp))%gulp;
    if (source >= valid) source = valid - 1 - (source-valid)%valid;
    return source;
}

/* Decode only the current fold span and restore the recorded mask,
   replacement and Zero-DM arithmetic while transposing TF -> FT. Rows
   from lookahead use their own gulp metadata, including reflected rows. */
template <int NBITS, bool SIGNED = false, bool FITS_U8 = false>
__global__ void cached_fold_transpose(const uint8_t* data, float* out, int nc,
                                      int copied, int gulp, int padded,
                                      const uint8_t* masks, const float* replacements,
                                      const float* means, float baseline,
                                      const float* coeff, FitsU8Layout layout, int* invalid) {
    __shared__ float tile[32][33];
    const unsigned ntiles = (nc+31)/32;
    const unsigned ct = blockIdx.x%ntiles, tt = blockIdx.x/ntiles;
    int c = ct*32+threadIdx.x, t = tt*32+threadIdx.y;
    for (int j=0; j<32; j+=8) {
        if (c < nc && t+j < padded) {
            int source = cached_source_row(t+j,copied,gulp,masks!=nullptr);
            float value=0.f;
            if (source >= 0) {
                if constexpr (FITS_U8) {
                    value=decode_fits_u8(data,coeff,layout,source,c);
                    if (!isfinite(value)) atomicExch(invalid,1);
                } else {
                    value=decode_filterbank<NBITS,SIGNED>(data,size_t(source)*nc+c);
                }
                if (masks) {
                    const size_t g=source/size_t(gulp);
                    if (masks[g*nc+c]) value=replacements[g];
                    if (means) value=__fadd_rn(__fsub_rn(value,means[source]),baseline);
                }
            }
            tile[threadIdx.y+j][threadIdx.x]=value;
        }
    }
    __syncthreads();
    c=ct*32+threadIdx.y;
    t=tt*32+threadIdx.x;
    for (int j=0; j<32; j+=8)
        if (c+j<nc && t<padded)
            out[size_t(c+j)*padded+t]=tile[threadIdx.x][threadIdx.y+j];
}
}

struct CachedRfiGulpReader::Impl {
    const NativeRfiCacheReader& cache;
    size_t gulp,nsamples,capacity,delay,row_bytes;
    int nc,nbits,device;
    bool preprocess,zerodm,native,fits_u8=false,signed_samples;
    std::unique_ptr<RawReader> calibrated;
    uint8_t *host[2]={},*d_data=nullptr,*d_masks=nullptr;
    float *d_replacements=nullptr,*d_means=nullptr;
    float* d_coeff=nullptr;
    int* d_invalid=nullptr;
    std::vector<float> coeff[2];
    cudaEvent_t transferred[2]={};
    std::future<bool> prefetch;
    size_t prefetched_index=0;

    Impl(const ObsHeader& header,size_t g,size_t max_padded,const NativeRfiCacheReader& source,
         bool rfi,bool zero):
        cache(source),gulp(g),nsamples(header.nsamples),capacity(max_padded),delay(max_padded-g),
        row_bytes(size_t(header.nchans)*sizeof(float)),nc(header.nchans),nbits(32),
        preprocess(rfi),zerodm(zero),native(false),signed_samples(header.signed_samples) {
        if (!gulp || capacity<gulp || !nsamples || nsamples>cache.samples() || nc<=0 ||
            capacity>size_t(INT_MAX) || (zerodm && !preprocess))
            throw std::invalid_argument("Invalid cached folding span");
        const char* native_setting=std::getenv("PISCES_RFI_NATIVE_INPUT");
        native=(!native_setting || std::atoi(native_setting)!=0) &&
            header.file_type==FileType::FILTERBANK && header.npol==1 &&
            header.nbits<=16 && header.zero_offset==0;
        if (native) {
            nbits=header.nbits;
            row_bytes=cache.row_bytes();
        } else {
            calibrated=std::make_unique<RawReader>(header,gulp,delay,nullptr,&cache);
            calibrated->set_overlap_reuse(false);
            if (!calibrated->open()) throw std::runtime_error("Cannot open calibrated RAM cache reader");
            fits_u8=(!native_setting || std::atoi(native_setting)!=0) && calibrated->supports_fits_u8();
            if (fits_u8) {
                nbits=8;
                row_bytes=cache.row_bytes();
            }
        }
        check(cudaGetDevice(&device));
    }

    void allocate() {
        /* Keep only two bounded pinned fold spans, never pin the full
           observation. Integer filterbank staging retains packed bytes. */
        for (int i=0; i<2; ++i) {
            check(cudaHostAlloc(&host[i],capacity*row_bytes,cudaHostAllocDefault));
            check(cudaEventCreateWithFlags(&transferred[i],cudaEventDisableTiming));
        }
        check(cudaMalloc(&d_data,capacity*row_bytes));
        if (fits_u8) {
            const size_t rows=capacity/calibrated->fits_u8_layout(0).nsblk+2;
            check(cudaMalloc(&d_coeff,rows*4*nc*sizeof(float)));
            check(cudaMalloc(&d_invalid,sizeof(int)));
        }
        if (preprocess) {
            const size_t ngulps=(capacity-1)/gulp+1;
            check(cudaMalloc(&d_masks,ngulps*nc));
            check(cudaMalloc(&d_replacements,ngulps*sizeof(float)));
            if (zerodm) check(cudaMalloc(&d_means,capacity*sizeof(float)));
        }
        std::cout << "[RFI cache] Folding input: " << (fits_u8 ? "GPU calibrated native " : native ? "packed " : "calibrated ")
                  << nbits << "-bit, " << row_bytes << " bytes per spectrum; "
                  << (preprocess ? "replaying saved masks and replacement" : "no RFI")
                  << (zerodm ? " and Zero-DM mean" : "") << '\n';
    }

    ~Impl() {
        if (prefetch.valid()) prefetch.wait();
        for (void* p : {(void*)d_data,(void*)d_masks,(void*)d_replacements,(void*)d_means,
                        (void*)d_coeff,(void*)d_invalid})
            if (p) cudaFree(p);
        for (int i=0; i<2; ++i) {
            if (transferred[i]) cudaEventDestroy(transferred[i]);
            if (host[i]) cudaFreeHost(host[i]);
        }
    }

    bool read_input(size_t index) {
        const int slot=index%2;
        check(cudaSetDevice(device));
        check(cudaEventSynchronize(transferred[slot]));
        const size_t start=index*gulp, avail=nsamples-start;
        const size_t padded=std::min(gulp,avail)+delay;
        if (native) {
            std::memcpy(host[slot],cache.native_data(start),std::min(avail,padded)*row_bytes);
            return true;
        }
        if (fits_u8) return calibrated->read_fits_u8_gulp(index,host[slot],coeff[slot]);
        return calibrated->read_stokes_gulp(index,reinterpret_cast<float*>(host[slot]));
    }

    bool prepare(size_t index,size_t padded,float* transposed,cudaStream_t stream) {
        if (index>(nsamples-1)/gulp || !transposed) return false;
        const size_t start=index*gulp, avail=nsamples-start;
        if (padded!=std::min(gulp,avail)+delay) return false;
        const size_t copied=std::min(avail,padded);
        const int slot=index%2;
        if (prefetch.valid()) {
            if (!prefetch.get()) return false;
            if (prefetched_index!=index && !read_input(index)) return false;
        } else if (!read_input(index)) return false;
        check(cudaMemcpyAsync(d_data,host[slot],copied*row_bytes,cudaMemcpyHostToDevice,stream));
        FitsU8Layout layout{};
        if (fits_u8) {
            layout=calibrated->fits_u8_layout(index);
            check(cudaMemcpyAsync(d_coeff,coeff[slot].data(),coeff[slot].size()*sizeof(float),
                                  cudaMemcpyHostToDevice,stream));
            check(cudaMemsetAsync(d_invalid,0,sizeof(int),stream));
        }
        check(cudaEventRecord(transferred[slot],stream));

        /* The next native slice or calibrated PSRFITS span is prepared on
           the other host slot while this GPU span is folded. */
        if (index<(nsamples-1)/gulp) {
            prefetched_index=index+1;
            prefetch=std::async(std::launch::async,[this,next=index+1] {return read_input(next);});
        }
        float baseline=0.f;
        if (preprocess) {
            const size_t blocks=(copied-1)/gulp+1;
            check(cudaMemcpyAsync(d_masks,cache.mask(index),blocks*nc,cudaMemcpyHostToDevice,stream));
            check(cudaMemcpyAsync(d_replacements,cache.replacements(index),blocks*sizeof(float),
                                  cudaMemcpyHostToDevice,stream));
            if (zerodm) {
                check(cudaMemcpyAsync(d_means,cache.means(start),copied*sizeof(float),
                                      cudaMemcpyHostToDevice,stream));
                baseline=cache.baseline();
            }
        }
        const unsigned tiles=((nc+31)/32)*((padded+31)/32);
        const dim3 block(32,8);
#define RESTORE(BITS,SIGNED) cached_fold_transpose<BITS,SIGNED><<<tiles,block,0,stream>>>(d_data,transposed,nc, \
        int(copied),int(gulp),int(padded),d_masks,d_replacements,d_means,baseline,nullptr,layout,nullptr)
        if (fits_u8) {
            cached_fold_transpose<8,false,true><<<tiles,block,0,stream>>>(d_data,transposed,nc,
                int(copied),int(gulp),int(padded),d_masks,d_replacements,d_means,baseline,d_coeff,layout,d_invalid);
            int invalid=0;
            check(cudaMemcpyAsync(&invalid,d_invalid,sizeof(int),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if (invalid) throw std::runtime_error("Nonfinite calibrated intensity");
        } else switch (nbits) {
        case 1: RESTORE(1,false); break;
        case 2: RESTORE(2,false); break;
        case 4: RESTORE(4,false); break;
        case 8:
            if (signed_samples) { RESTORE(8,true); }
            else { RESTORE(8,false); }
            break;
        case 16:
            if (signed_samples) { RESTORE(16,true); }
            else { RESTORE(16,false); }
            break;
        case 32: RESTORE(32,false); break;
        default: throw std::runtime_error("Unsupported cached fold bit depth");
        }
#undef RESTORE
        check(cudaGetLastError());
        return true;
    }
};

CachedRfiGulpReader::CachedRfiGulpReader(const ObsHeader& header,size_t gulp,size_t max_padded,
                                       const NativeRfiCacheReader& cache,bool preprocess,bool zerodm):
    impl_(new Impl(header,gulp,max_padded,cache,preprocess,zerodm)) {
    impl_->allocate();
}

CachedRfiGulpReader::~CachedRfiGulpReader()=default;

bool CachedRfiGulpReader::prepare(size_t g,size_t padded,float* transposed,cudaStream_t stream) {
    return impl_->prepare(g,padded,transposed,stream);
}

std::vector<int> load_rfi_zap(const std::string& filename,int nchan) {
    std::vector<int> mask(nchan);
    if(filename.empty())return mask;
    std::ifstream input(filename);if(!input)throw std::runtime_error("Cannot open zap list");
    std::string text((std::istreambuf_iterator<char>(input)),{});
    std::replace(text.begin(),text.end(),',',' ');std::istringstream stream(text);std::string token;
    while(stream>>token) {
        std::vector<int> fields;std::istringstream parts(token);std::string item;
        while(std::getline(parts,item,':')) {
            size_t used=0;int value=std::stoi(item,&used);
            if(used!=item.size())throw std::runtime_error("Invalid token in zap list");fields.push_back(value);
        }
        if(fields.empty() || fields.size()>3 || token.back()==':')throw std::runtime_error("Invalid zap range");
        int first=fields[0],last=fields.size()>1?fields[1]:first,step=fields.size()>2?fields[2]:(last>=first?1:-1);
        if(!step || (int64_t(last)-first)*step<0 || first<0 || first>=nchan || last<0 || last>=nchan)throw std::runtime_error("Invalid zap range or channel index");
        for(int64_t c=first;step>0?c<=last:c>=last;c+=step)mask[c]=1;
    }
    if(std::all_of(mask.begin(),mask.end(),[](int x){return x!=0;}))throw std::runtime_error("All channels are zapped");
    return mask;
}
