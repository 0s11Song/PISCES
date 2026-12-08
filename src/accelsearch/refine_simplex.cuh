__device__ double norm_two(double2 v)
{
    double x=fabs(v.x), y=fabs(v.y);
    if (x<y) { double q=x/y; return y*sqrt(1+q*q); }
    if (x>0) { double q=y/x; return x*sqrt(1+q*q); }
    return 0;
}

struct Triangle {
    double2 x[3], center;
    double f[3], size2;
    
    __device__ void recenter() {
        constexpr double third=1.0/3.0;
        center=make_double2((x[0].x+x[1].x+x[2].x)*third,(x[0].y+x[1].y+x[2].y)*third);
        resize();
    }
    __device__ void resize() {
        double sum=0;
        for (auto p:x) {
            double d=norm_two(make_double2(p.x-center.x,p.y-center.y));
            sum+=d*d;
        }
        size2=sum/3;
    }
    __device__ double2 proposal(int high,double coeff) const {
        double a=(1-coeff)*1.5, b=(3*coeff-1)*0.5;
        return make_double2(a*center.x+b*x[high].x,a*center.y+b*x[high].y);
    }
    __device__ void replace(int high,double2 p,double value) {
        constexpr double third=1.0/3.0;
        const auto old=x[high];
        double2 delta=make_double2(p.x-old.x,p.y-old.y);
        double dot=(old.x-center.x)*delta.x+(old.y-center.y)*delta.y, n=norm_two(delta);
        size2+=(2*third)*dot+(2*third)*(n*n/3.0);
        center.x=(center.x-third*old.x)+third*p.x;
        center.y=(center.y-third*old.y)+third*p.y;
        x[high]=p;
        f[high]=value;
    }
};

template<int Warps>
__device__ double2 minimize(const float2 *data, int n, int count, double2 p,
                             double step, double tol, int hw, const float *loc,
                             double *values, ResponseCache &cache, int warp, int lane)
{
    Triangle t{};
    t.x[0]=p; t.x[1]=make_double2(p.x+step,p.y); t.x[2]=make_double2(p.x,p.y+step);
    auto eval = [&](double2 q) { return cost<Warps>(data,n,count,q,hw,loc,values,cache,warp,lane); };
    for (int i=0; i<3; ++i) t.f[i]=eval(t.x[i]);
    t.recenter();
    for (int i=0; i<5000; ++i) {
        int lo=0,hi=0,second=1;
        for (int k=1; k<3; ++k) {
            if (t.f[k]<t.f[lo]) lo=k;
            else if (t.f[k]>t.f[hi]) { second=hi; hi=k; }
            else if (t.f[k]>t.f[second]) second=k;
        }
        double2 reflection=t.proposal(hi,-1);
        double refl=eval(reflection);
        if (refl<t.f[lo]) {
            double2 expansion=t.proposal(hi,-2);
            double exp=eval(expansion);
            if(exp<t.f[lo]) t.replace(hi,expansion,exp);
            else t.replace(hi,reflection,refl);
        } else if(refl>t.f[second]) {
            if(refl<=t.f[hi]) t.replace(hi,reflection,refl);
            double2 contraction=t.proposal(hi,0.5);
            double value=eval(contraction);
            if(value<=t.f[hi]) t.replace(hi,contraction,value);
            else {
                for(int k=0; k<3; ++k) if(k!=lo) {
                    t.x[k]=make_double2(.5*(t.x[k].x+t.x[lo].x),.5*(t.x[k].y+t.x[lo].y));
                    t.f[k]=eval(t.x[k]);
                }
                t.recenter();
            }
        } else t.replace(hi,reflection,refl);
        if(t.size2<=0) t.resize();
        if(sqrt(t.size2)<tol) break;
    }
    int best=0;
    for(int k=1; k<3; ++k) if(t.f[k]<t.f[best]) best=k;
    return t.x[best];
}
