// One block per state/action. Inputs are affine predictions in the fixed spline basis.
extern "C" __global__ void score(const float* slack, const float* dw, const float* mem,
 const float* mx, const float* noise, const float* cm, const float* ch, const float* coeff,
 float* ans, int na, int width, int paths, float first, float bias) {
    int i=blockIdx.x, t=threadIdx.x;
    float m=mem[i/na];
    float z=0.f;
    #pragma unroll
    for(int j=0;j<32;j++)
        z=fmaxf(z,slack[i*32+j]+dw[j*paths+t]);
    float inc=fmaxf(0.f,z-m)*50.f;
    float loss=first*float(m==0.f&&z>0.f)+inc*(1.f+.25f*(m*100.f+inc));
    float peak=fmaxf(m,z)*50.f, hit=float(peak>0.f);
    float v=0.f;
    #pragma unroll 4
    for(int j=0;j<width;j++){
        float y=fmaxf(0.f,mx[i*width+j]+noise[j*paths+t]+cm[j]*peak+ch[j]*hit);
        v=fmaf(y*y,coeff[j],v);
    }
    loss+=.01f*expm1f(fmaxf(0.f,fminf(9.f,v+bias)));
    __shared__ float r[128];
    r[t]=loss;
    __syncthreads();
    for(int s=paths/2;s>0;s>>=1){
        if(t<s) r[t]+=r[t+s];
        __syncthreads();
    }
    if(t==0) ans[i]=r[0]/paths;
}
