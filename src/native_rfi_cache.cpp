#include "native_rfi_cache.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <fstream>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr size_t HEADER_BYTES = 4096;
constexpr size_t ALIGN_BYTES = 64;
constexpr uint32_t FORMAT_VERSION = 1;
constexpr uint32_t PREPROCESS = 1, ZERODM = 2, IQRM = 4, EDGE = 8;
constexpr char MAGIC[8] = {'P','I','S','C','R','F','I','1'};

/* All numerical arrays use host byte order, including CFITSIO's converted
   16/32-bit DATA. Packed sub-byte groups retain the source format's order.
   The versioned file is private to the current build/run, not portable data. */
struct CacheHeader {
    char magic[8];
    uint32_t version, ready;
    uint64_t size, samples, sample_offset, gulp, gulps, row_bytes;
    uint64_t first_subint, nsubints;
    uint64_t data, calibration, zap, mask, replacement, mean;
    uint64_t device, inode, source_bytes;
    int64_t mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    uint32_t file_type, nchan, nbits, source_planes, stored_planes, nsblk, signed_samples;
    uint32_t flags, radius_channels;
    int32_t mode;
    float sigma, radius_frac, baseline;
    double geofactor, zero_offset, tsamp, tstart_mjd;
    char pol_type[16];
};
static_assert(sizeof(CacheHeader) <= HEADER_BYTES && offsetof(CacheHeader, ready) == 12,
              "Native cache header layout changed");

[[noreturn]] void cache_error(const std::string& message) {
    throw std::runtime_error("Native RFI cache: " + message);
}

uint64_t add(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) cache_error("size overflow");
    return a+b;
}
uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > std::numeric_limits<uint64_t>::max()/a) cache_error("size overflow");
    return a*b;
}
uint64_t align(uint64_t value) {
    return add(value,ALIGN_BYTES-1) / ALIGN_BYTES * ALIGN_BYTES;
}
uint64_t allocate(uint64_t& cursor, uint64_t size) {
    const uint64_t offset=align(cursor);
    cursor=add(offset,size);
    return offset;
}

CacheHeader layout(const ObsHeader& h, size_t gulp, size_t samples,
                   bool preprocess, bool zerodm) {
    if (h.nchans<=0 || h.npol<=0 || !gulp || !samples || samples>h.nsamples ||
        (zerodm && !preprocess) ||
        (h.nbits!=1 && h.nbits!=2 && h.nbits!=4 && h.nbits!=8 && h.nbits!=16 && h.nbits!=32))
        cache_error("invalid dimensions");
    CacheHeader c{};
    std::copy(std::begin(MAGIC),std::end(MAGIC),c.magic);
    c.version=FORMAT_VERSION;
    c.samples=samples; c.sample_offset=h.sample_offset;
    c.gulp=gulp; c.gulps=(samples-1)/gulp+1;
    c.file_type=static_cast<uint32_t>(h.file_type);
    c.nchan=h.nchans; c.nbits=h.nbits; c.source_planes=h.npol; c.stored_planes=h.npol;
    const uint64_t plane_bits=mul(h.nchans,h.nbits);
    if (mul(plane_bits,h.npol)%8) cache_error("non-byte-aligned native spectrum");
    if (h.file_type==FileType::PSRFITS) {
        if (h.samppersubint<=0) cache_error("invalid NSBLK");
        c.nsblk=h.samppersubint;
        c.first_subint=h.sample_offset/c.nsblk;
        c.nsubints=(add(h.sample_offset,samples-1)/c.nsblk)-c.first_subint+1;
        /* Keep the two independent AA/BB codes; a pre-calibration sum would
           change the established Stokes-I rounding even for equal scales. */
        const int needed=(h.pol_type=="AABB" || h.pol_type=="AABBCRCI") ? 2 : 1;
        if (needed>h.npol) cache_error("invalid polarization layout");
        if (mul(plane_bits,needed)%8==0) c.stored_planes=needed;
    } else if (h.file_type!=FileType::FILTERBANK || h.npol!=1) {
        cache_error("unsupported DATA layout");
    }
    c.row_bytes=mul(plane_bits,c.stored_planes)/8;
    c.signed_samples=h.signed_samples;
    c.zero_offset=h.zero_offset; c.tsamp=h.tsamp; c.tstart_mjd=h.tstart_mjd;
    if(h.pol_type.size()>=sizeof(c.pol_type)) cache_error("invalid POL_TYPE");
    std::memcpy(c.pol_type,h.pol_type.data(),h.pol_type.size());
    uint64_t cursor=HEADER_BYTES;
    c.data=allocate(cursor,mul(c.samples,c.row_bytes));
    c.calibration=allocate(cursor,mul(mul(c.nsubints,c.nchan),mul(1+2*c.stored_planes,sizeof(float))));
    c.zap=allocate(cursor,c.nchan);
    c.mask=allocate(cursor,preprocess?mul(c.gulps,c.nchan):0);
    c.replacement=allocate(cursor,preprocess?mul(c.gulps,sizeof(float)):0);
    c.mean=allocate(cursor,zerodm?mul(c.samples,sizeof(float)):0);
    c.size=align(cursor);
    if (c.size>std::numeric_limits<size_t>::max() || c.size>std::numeric_limits<off_t>::max())
        cache_error("file too large");
    return c;
}

void source_identity(CacheHeader& c, const std::string& path) {
    struct stat s{};
    if (::stat(path.c_str(),&s)!=0 || !S_ISREG(s.st_mode)) cache_error("cannot stat source");
    c.device=s.st_dev; c.inode=s.st_ino; c.source_bytes=s.st_size;
    c.mtime_sec=s.st_mtim.tv_sec; c.mtime_nsec=s.st_mtim.tv_nsec;
    c.ctime_sec=s.st_ctim.tv_sec; c.ctime_nsec=s.st_ctim.tv_nsec;
}

void config_metadata(CacheHeader& c, bool preprocess, bool zerodm,
                     const IqrmConfig& config, bool iqrm) {
    c.flags=(preprocess?PREPROCESS:0)|(zerodm?ZERODM:0)|(iqrm?IQRM:0);
    if (iqrm) {
        c.flags|=config.edge_supplement?EDGE:0;
        c.radius_channels=config.radius_channels; c.sigma=config.nsigma;
        c.radius_frac=config.radius_frac; c.mode=config.mode; c.geofactor=config.geofactor;
    }
}

std::vector<uint8_t> mask_bytes(const std::vector<int>& zap, size_t nchan) {
    if(zap.size()!=nchan) cache_error("invalid manual zap mask size");
    std::vector<uint8_t> bytes(nchan);
    for(size_t ch=0;ch<nchan;++ch) bytes[ch]=zap[ch]!=0;
    return bytes;
}

void write_exact(int fd, const void* src, size_t bytes, uint64_t offset) {
    const auto* p=static_cast<const uint8_t*>(src);
    while (bytes) {
        const ssize_t n=::pwrite(fd,p,bytes,static_cast<off_t>(offset));
        if(n<0 && errno==EINTR) continue;
        if(n<=0) cache_error("write failed: "+std::string(std::strerror(errno)));
        p+=n; bytes-=n; offset+=n;
    }
}
} // namespace

size_t native_rfi_cache_bytes(const ObsHeader& header, size_t gulp,
                              size_t samples, bool preprocess, bool zerodm) {
    return layout(header,gulp,samples,preprocess,zerodm).size;
}

struct NativeRfiCacheWriter::Impl {
    CacheHeader h{};
    std::string source;
    int fd=-1;
    size_t written=0, calibration_rows=0, rfi_gulps=0;
    uint64_t reserve_bytes=0;
    std::chrono::steady_clock::time_point next_check{};
    std::vector<uint8_t> compact;
    ~Impl() { if(fd>=0) ::close(fd); }

    /* ftruncate sets a logical length, not a physical allocation in tmpfs.
       Count only not-yet-allocated cache bytes against available RAM. */
    void check_memory() {
        const auto now=std::chrono::steady_clock::now();
        if(now<next_check) return;
        next_check=now+std::chrono::seconds(1);
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t available=0;
        bool found=false;
        while(meminfo>>key) {
            if(key=="MemAvailable:") { found=bool(meminfo>>available); break; }
            std::string rest;
            std::getline(meminfo,rest);
        }
        struct stat s{};
        if(!found || ::fstat(fd,&s)!=0) cache_error("cannot check RAM reservation");
        available=mul(available,1024);
        const uint64_t allocated=mul(uint64_t(s.st_blocks),512);
        const uint64_t remaining=h.size>allocated?h.size-allocated:0;
        if(available<reserve_bytes || available-reserve_bytes<remaining)
            cache_error("available RAM below cache remainder and memory reserve");
    }
};

NativeRfiCacheWriter::NativeRfiCacheWriter(const std::string& path, const ObsHeader& header,
        size_t gulp, size_t cached_samples, bool preprocess, bool zerodm,
        const std::vector<int>& zap, const IqrmConfig& config, bool iqrm, uint64_t max_bytes,
        uint64_t reserve_bytes)
        : impl_(new Impl) {
    auto& p=*impl_;
    p.h=layout(header,gulp,cached_samples,preprocess,zerodm);
    if(p.h.size>max_bytes) cache_error("layout exceeds reserved bytes");
    p.reserve_bytes=reserve_bytes;
    p.source=header.filename;
    source_identity(p.h,p.source);
    config_metadata(p.h,preprocess,zerodm,config,iqrm);
    auto z=mask_bytes(zap,p.h.nchan);
    p.fd=::open(path.c_str(),O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if(p.fd<0) cache_error("cannot create cache: "+std::string(std::strerror(errno)));
    if(::ftruncate(p.fd,static_cast<off_t>(p.h.size))!=0)
        cache_error("cannot size cache: "+std::string(std::strerror(errno)));
    write_exact(p.fd,&p.h,sizeof(p.h),0);
    write_exact(p.fd,z.data(),z.size(),p.h.zap);
}
NativeRfiCacheWriter::~NativeRfiCacheWriter()=default;

void NativeRfiCacheWriter::set_signed_samples(bool value) {
    auto& p=*impl_;
    if(p.written && p.h.signed_samples!=value) cache_error("DATA type changed");
    p.h.signed_samples=value;
}

/* RawReader may consume overlapping delay spans. Publish each real sample
   exactly once in chronological order; never cache padded or reflected data. */
void NativeRfiCacheWriter::record_data(size_t start, size_t count, const uint8_t* raw) {
    auto& p=*impl_;
    if(start>=p.h.samples || !count) return;
    count=std::min(count,size_t(p.h.samples-start));
    if(start>p.written) cache_error("gap in native DATA");
    const size_t skip=std::min(count,p.written-start);
    const size_t original_row=size_t(p.h.nchan)*p.h.nbits*p.h.source_planes/8;
    start+=skip; count-=skip; raw+=skip*original_row;
    if(!count) return;
    p.check_memory();
    if(p.h.row_bytes!=original_row) {
        p.compact.resize(count*p.h.row_bytes);
        for(size_t t=0;t<count;++t)
            std::memcpy(p.compact.data()+t*p.h.row_bytes,raw+t*original_row,p.h.row_bytes);
        raw=p.compact.data();
    }
    write_exact(p.fd,raw,count*p.h.row_bytes,p.h.data+start*p.h.row_bytes);
    p.written+=count;
}

void NativeRfiCacheWriter::record_calibration(size_t absolute_row,
        const std::vector<float>& weights, const std::vector<float>& scales,
        const std::vector<float>& offsets) {
    auto& p=*impl_;
    if(absolute_row<p.h.first_subint || absolute_row-p.h.first_subint>=p.h.nsubints) return;
    const size_t row=absolute_row-p.h.first_subint;
    if(row<p.calibration_rows) return;
    const size_t pol_values=size_t(p.h.stored_planes)*p.h.nchan;
    if(row!=p.calibration_rows || weights.size()!=p.h.nchan ||
       scales.size()<pol_values || offsets.size()<pol_values) cache_error("invalid calibration row");
    uint64_t pos=p.h.calibration+(p.h.nchan+2*pol_values)*sizeof(float)*row;
    write_exact(p.fd,weights.data(),p.h.nchan*sizeof(float),pos);
    pos+=p.h.nchan*sizeof(float);
    write_exact(p.fd,scales.data(),pol_values*sizeof(float),pos);
    pos+=pol_values*sizeof(float);
    write_exact(p.fd,offsets.data(),pol_values*sizeof(float),pos);
    ++p.calibration_rows;
}

void NativeRfiCacheWriter::record_rfi(size_t gulp_index,const uint8_t* applied_mask,
        float replacement,float baseline,const float* means,size_t valid_samples) {
    auto& p=*impl_;
    if(!(p.h.flags&PREPROCESS) || gulp_index>=p.h.gulps || gulp_index!=p.rfi_gulps ||
       !applied_mask || !std::isfinite(replacement) || !std::isfinite(baseline) ||
       valid_samples!=std::min(p.h.gulp,p.h.samples-gulp_index*p.h.gulp))
        cache_error("invalid RFI gulp record");
    if(gulp_index==0) p.h.baseline=baseline;
    else if(std::memcmp(&p.h.baseline,&baseline,sizeof(float))) cache_error("RFI baseline changed");
    write_exact(p.fd,applied_mask,p.h.nchan,p.h.mask+gulp_index*p.h.nchan);
    write_exact(p.fd,&replacement,sizeof(float),p.h.replacement+gulp_index*sizeof(float));
    if(p.h.flags&ZERODM) {
        if(!means) cache_error("missing Zero-DM means");
        write_exact(p.fd,means,valid_samples*sizeof(float),p.h.mean+gulp_index*p.h.gulp*sizeof(float));
    }
    ++p.rfi_gulps;
}

void NativeRfiCacheWriter::finish() {
    auto& p=*impl_;
    if(p.written!=p.h.samples || p.calibration_rows!=p.h.nsubints ||
       ((p.h.flags&PREPROCESS) && p.rfi_gulps!=p.h.gulps)) cache_error("incomplete cache");
    CacheHeader current=p.h;
    source_identity(current,p.source);
    if(current.device!=p.h.device || current.inode!=p.h.inode ||
       current.source_bytes!=p.h.source_bytes || current.mtime_sec!=p.h.mtime_sec ||
       current.mtime_nsec!=p.h.mtime_nsec || current.ctime_sec!=p.h.ctime_sec ||
       current.ctime_nsec!=p.h.ctime_nsec) cache_error("source changed while caching");
    /* The owner launches readers only after successful writer exit. Publish
       the header last, with the ready flag set only after every write. */
    p.h.ready=1;
    write_exact(p.fd,&p.h,sizeof(p.h),0);
}

struct NativeRfiCacheReader::Impl {
    CacheHeader h{};
    int fd=-1;
    const uint8_t* mapped=nullptr;
    size_t mapped_size=0;
    ~Impl() {
        if(mapped) ::munmap(const_cast<uint8_t*>(mapped),mapped_size);
        if(fd>=0) ::close(fd);
    }
};

NativeRfiCacheReader::NativeRfiCacheReader(const std::string& path, const ObsHeader& header,
        size_t gulp, size_t required_samples, bool preprocess, bool zerodm,
        const std::vector<int>& zap,const IqrmConfig& config,bool iqrm) : impl_(new Impl) {
    auto& p=*impl_;
    p.fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    struct stat s{};
    if(p.fd<0 || ::fstat(p.fd,&s)!=0 || !S_ISREG(s.st_mode) ||
       s.st_size<static_cast<off_t>(HEADER_BYTES) ||
       uint64_t(s.st_size)>std::numeric_limits<size_t>::max()) cache_error("cannot read cache");
    p.mapped_size=s.st_size;
    void* mapped=::mmap(nullptr,p.mapped_size,PROT_READ,MAP_SHARED,p.fd,0);
    if(mapped==MAP_FAILED) cache_error("cannot map cache");
    p.mapped=static_cast<const uint8_t*>(mapped);
    std::memcpy(&p.h,p.mapped,sizeof(p.h));
    const auto& a=p.h;
    if(std::memcmp(a.magic,MAGIC,sizeof(MAGIC)) || a.version!=FORMAT_VERSION ||
       a.ready!=1 || !required_samples || required_samples>a.samples || a.samples>header.nsamples ||
       a.size!=p.mapped_size) cache_error("incomplete or incompatible cache");
    CacheHeader e=layout(header,gulp,a.samples,preprocess,zerodm);
    source_identity(e,header.filename);
    config_metadata(e,preprocess,zerodm,config,iqrm);
    /* FITS signedness is defined by the actual DATA column type. The source
       identity verifies it has not changed since RawReader detected it. */
    if(header.file_type==FileType::PSRFITS) e.signed_samples=a.signed_samples;
    if(a.size!=e.size || a.sample_offset!=e.sample_offset || a.gulp!=e.gulp ||
       a.gulps!=e.gulps || a.row_bytes!=e.row_bytes || a.first_subint!=e.first_subint ||
       a.nsubints!=e.nsubints || a.data!=e.data || a.calibration!=e.calibration ||
       a.zap!=e.zap || a.mask!=e.mask || a.replacement!=e.replacement || a.mean!=e.mean ||
       a.device!=e.device || a.inode!=e.inode || a.source_bytes!=e.source_bytes ||
       a.mtime_sec!=e.mtime_sec || a.mtime_nsec!=e.mtime_nsec || a.ctime_sec!=e.ctime_sec ||
       a.ctime_nsec!=e.ctime_nsec || a.file_type!=e.file_type || a.nchan!=e.nchan ||
       a.nbits!=e.nbits || a.source_planes!=e.source_planes || a.stored_planes!=e.stored_planes ||
       a.nsblk!=e.nsblk || a.signed_samples!=e.signed_samples || a.signed_samples>1 ||
       a.flags!=e.flags || a.radius_channels!=e.radius_channels || a.mode!=e.mode ||
       a.sigma!=e.sigma || a.radius_frac!=e.radius_frac || a.geofactor!=e.geofactor ||
       a.zero_offset!=e.zero_offset || a.tsamp!=e.tsamp || a.tstart_mjd!=e.tstart_mjd ||
       std::memcmp(a.pol_type,e.pol_type,sizeof(a.pol_type)))
        cache_error("source, layout or RFI options disagree");
    auto z=mask_bytes(zap,a.nchan);
    if(std::memcmp(p.mapped+a.zap,z.data(),z.size())) cache_error("manual zap mask disagrees");
    if((a.flags&PREPROCESS) && !std::isfinite(a.baseline)) cache_error("invalid RFI baseline");
}
NativeRfiCacheReader::~NativeRfiCacheReader()=default;

const uint8_t* NativeRfiCacheReader::native_data(size_t start) const {
    if(start>=impl_->h.samples) cache_error("native sample index out of range");
    return impl_->mapped+impl_->h.data+start*impl_->h.row_bytes;
}
size_t NativeRfiCacheReader::row_bytes() const { return impl_->h.row_bytes; }
size_t NativeRfiCacheReader::samples() const { return impl_->h.samples; }
int NativeRfiCacheReader::stored_planes() const { return impl_->h.stored_planes; }
bool NativeRfiCacheReader::signed_samples() const { return impl_->h.signed_samples; }
void NativeRfiCacheReader::copy_calibration(size_t absolute_row,std::vector<float>& weights,
        std::vector<float>& scales,std::vector<float>& offsets) const {
    const auto& h=impl_->h;
    if(absolute_row<h.first_subint || absolute_row-h.first_subint>=h.nsubints)
        cache_error("calibration index out of range");
    const size_t count=size_t(h.nchan)*h.stored_planes, row=absolute_row-h.first_subint;
    const auto* p=reinterpret_cast<const float*>(impl_->mapped+h.calibration)+(h.nchan+2*count)*row;
    weights.assign(p,p+h.nchan); p+=h.nchan;
    scales.assign(p,p+count); p+=count;
    offsets.assign(p,p+count);
}
const uint8_t* NativeRfiCacheReader::mask(size_t gulp_index) const {
    if(!(impl_->h.flags&PREPROCESS) || gulp_index>=impl_->h.gulps) cache_error("RFI mask index out of range");
    return impl_->mapped+impl_->h.mask+gulp_index*impl_->h.nchan;
}
const float* NativeRfiCacheReader::replacements(size_t gulp_index) const {
    if(!(impl_->h.flags&PREPROCESS) || gulp_index>=impl_->h.gulps) cache_error("replacement index out of range");
    return reinterpret_cast<const float*>(impl_->mapped+impl_->h.replacement)+gulp_index;
}
float NativeRfiCacheReader::replacement(size_t gulp_index) const { return *replacements(gulp_index); }
float NativeRfiCacheReader::baseline() const { return impl_->h.baseline; }
const float* NativeRfiCacheReader::means(size_t start) const {
    if(!(impl_->h.flags&ZERODM)) return nullptr;
    if(start>=impl_->h.samples) cache_error("Zero-DM mean index out of range");
    return reinterpret_cast<const float*>(impl_->mapped+impl_->h.mean)+start;
}
