// One state and one feedback plan per block, 128 conditional forecasts in parallel.
// q: 4 diagonal 2x2 blocks of Fs, Ds, two displacement rows, gains, bounds.
// v: first action, then the offsets in u_t = project25(v_t - K_t x_t).
extern "C" __global__ void score(
  const float* x, const float* mem, const float* v, const float* q,
  const float* noise, float* loss, int J, int N, int S, int old)
{
  int i = blockIdx.x / J, t = threadIdx.x, s = t + 128 * blockIdx.y;
  const float *p = v + blockIdx.x * N;
  const float *edge = q + 40 + 8*N;
  float z[8];
  #pragma unroll
  for(int j=0;j<8;j++) z[j] = x[8*i+j];
  float peak = mem[i], c=0.f;
  for (int k=0;k<N;k++) {
    float u = p[k];
    if(k>0) {
      #pragma unroll
      for(int j=0;j<8;j++) u-=q[40+8*k+j]*z[j];
      u = rintf(fminf(12.f, fmaxf(-12.f, u*(12.f/1.1f))))*(1.1f/12.f);
    }
    c += (old ? .009f : .0036f)*u*u;
    #pragma unroll 2
    for (int h=0;h<8;h++) {
      const float* w = noise + ((k*8+h)*8)*S+s;
      #pragma unroll
      for(int j=0;j<8;j+=2) {
        float a=z[j], b=z[j+1];
        z[j]   = q[j*2]*a + q[j*2+1]*b + q[16+j]*u + w[j*S];
        z[j+1] = q[j*2+2]*a + q[j*2+3]*b + q[17+j]*u + w[(j+1)*S];
      }
      if(!old || h==7) {
        float y=0.f, b=0.f;
        #pragma unroll
        for(int j=0;j<8;j+=2) {
          y+=q[24+j]*z[j]; b+=q[32+j]*z[j];
        }
        const float *e=edge+32*k+4*h;
        float s0=fmaxf(y-e[0],-y-e[2]), s1=fmaxf(b-e[1],-b-e[3]);
        if (!old) peak=fmaxf(peak,fmaxf(s0,s1));
        else {
          // The old controller's endpoint penalty and quadratic cost, scaled by 300.
          float wt=(k==N-1 ? .075f : .15f);
          float a=fmaxf(0.f,s0), d=fmaxf(0.f,s1);
          c+=wt*14400.f*(a*a+d*d);
          #pragma unroll
          for (int j=0;j<8;j+=2) {
            c+=.5f*((wt*.18f+(k==N-1?.32f:0.f))*z[j]*z[j]+
                     (wt*.065f+(k==N-1?.13f:0.f))*z[j+1]*z[j+1]);
          }
        }
      }
    }
  }
  if(!old) {
    float a=mem[i]*50.f, b=peak*50.f;
    c+=float(a==0.f && b>0.f) + (b-a)*(1.f+.25f*(b+a));
  }
  __shared__ float partial[128];
  partial[t]=c;
  __syncthreads();
  #pragma unroll
  for(int n=64;n>0;n>>=1) {
    if(t<n) partial[t]+=partial[t+n];
    __syncthreads();
  }
  if(t==0) loss[blockIdx.x*gridDim.y+blockIdx.y]=partial[0]/128.f;
}
