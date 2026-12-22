// runtime_probe2 — execute the gfx900 instructions the assembler accepted; check values
// (probe #2: the assembler says they exist; does the Vega 10 silicon agree?)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP error %s @ %d\n", hipGetErrorString(e), __LINE__); return 1;} } while(0)

__global__ void k_pk_mul(const unsigned* a, const unsigned* b, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x = a[i], y = b[i], z;
  asm volatile("v_pk_mul_f16 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  o[i] = z;
}
__global__ void k_pk_fma(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x = a[i], y = b[i], w = c[i], z;
  asm volatile("v_pk_fma_f16 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_cvt_f16_f32(const float* a, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  float x = a[i]; unsigned z;
  asm volatile("v_cvt_f16_f32 %0, %1" : "=v"(z) : "v"(x));
  o[i] = z;
}
__global__ void k_cvt_f32_f16(const unsigned* a, float* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x = a[i]; float z;
  asm volatile("v_cvt_f32_f16 %0, %1" : "=v"(z) : "v"(x));
  o[i] = z;
}
__global__ void k_med3(const float* a, const float* b, const float* c, float* o) {
  int i = threadIdx.x; if (i >= 4) return;
  float x=a[i], y=b[i], w=c[i], z;
  asm volatile("v_med3_f32 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_sad(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], w=c[i], z;
  asm volatile("v_sad_u32 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_bfe(const unsigned* a, unsigned* w, unsigned* off, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=w[i], ww=off[i], z;
  asm volatile("v_bfe_u32 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(ww));
  o[i] = z;
}
__global__ void k_alignbit(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], w=c[i], z;
  asm volatile("v_alignbit_b32 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_perm(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], w=c[i], z;
  asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_mac(const float* a, const float* b, const float* c, float* o) {
  int i = threadIdx.x; if (i >= 4) return;
  float x=a[i], y=b[i], z=c[i];
  asm volatile("v_mac_f32 %0, %1, %2" : "+v"(z) : "v"(x), "v"(y));
  o[i] = z;
}
__global__ void k_lshl_or(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], w=c[i], z;
  asm volatile("v_lshl_or_b32 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_mbcnt(const unsigned* a, const unsigned* b, unsigned* o) {
  int i = threadIdx.x; if (i >= 8) return;
  unsigned x=a[i], y=b[i], z;
  asm volatile("v_mbcnt_lo_u32_b32 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  o[i] = z;
}


__global__ void k_add_f16(const unsigned* a, const unsigned* b, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], z;
  asm volatile("v_add_f16 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  o[i] = z;
}
__global__ void k_fma_f16(const unsigned* a, const unsigned* b, const unsigned* c, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], w=c[i], z;
  asm volatile("v_fma_f16 %0, %1, %2, %3" : "=v"(z) : "v"(x), "v"(y), "v"(w));
  o[i] = z;
}
__global__ void k_pk_max_f16(const unsigned* a, const unsigned* b, unsigned* o) {
  int i = threadIdx.x; if (i >= 4) return;
  unsigned x=a[i], y=b[i], z;
  asm volatile("v_pk_max_f16 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  o[i] = z;
}

int main() {
  unsigned a[4], b[4], c[4], o[4]; float fa[4], fb[4], fc[4], fo[4];
  unsigned *da,*db,*dc,*dout; float *dfa,*dfb,*dfc,*dfo;
  CHECK(hipMalloc(&da, 64)); CHECK(hipMalloc(&db, 64)); CHECK(hipMalloc(&dc, 64)); CHECK(hipMalloc(&dout, 64));
  CHECK(hipMalloc(&dfa, 16)); CHECK(hipMalloc(&dfb, 16)); CHECK(hipMalloc(&dfc, 16)); CHECK(hipMalloc(&dfo, 16));

  // v_pk_mul_f16: (1.5,2.0)*(3.0,-1.0) -> (4.5,-2.0)
  a[0]=0x40003e00; b[0]=0xbc004200; c[0]=0;
  // v_pk_fma_f16: (2,1)*(3,4)+(1,0.5) -> (7.0,4.5)
  // run separately below
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice));
  k_pk_mul<<<1,32>>>(da,db,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_pk_mul_f16: %08x (want c0004480)\n", o[0]);

  a[0]=0x40003e00; b[0]=0x40004000; c[0]=0x3c004000; // hi: 1.0*2.0+1.0=3.0(0x4200); lo: 1.5*2+0.5? let's do simple
  a[0]=0x3c004000; b[0]=0x40004000; c[0]=0x3c004000; // lo 2*2+1=5 (0x4500), hi 1*1? hmm
  // simpler exact: lo: 2*3+1=7 -> 0x4700 ; hi: 1*4+0.5=4.5 -> 0x4480
  a[0]=0x3c004000; b[0]=0x40804040; c[0]=0x38003c00;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,c,16,hipMemcpyHostToDevice));
  k_pk_fma<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_pk_fma_f16: %08x\n", o[0]);

  fa[0]=1.0f; fa[1]=-2.0f; fa[2]=0.5f; fa[3]=65504.0f;
  CHECK(hipMemcpy(dfa,fa,16,hipMemcpyHostToDevice));
  k_cvt_f16_f32<<<1,32>>>(dfa,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_cvt_f16_f32: %04x %04x %04x %04x (want 3c00 c000 3800 7bff)\n", o[0]&0xffff,o[1]&0xffff,o[2]&0xffff,o[3]&0xffff);

  a[0]=0x40003c00; a[1]=0xbc003e00; a[2]=0x00003c00; a[3]=0x7bff7bff;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice));
  k_cvt_f32_f16<<<1,32>>>(da,dfo); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(fo,dfo,16,hipMemcpyDeviceToHost));
  printf("v_cvt_f32_f16: %g %g %g %g (want 1 1.5 -2 65504)\n", fo[0],fo[1],fo[2],fo[3]);

  fa[0]=3; fa[1]=1; fa[2]=2; fa[3]=-4; fb[0]=1; fb[1]=2; fb[2]=3; fb[3]=0; fc[0]=2; fc[1]=3; fc[2]=1; fc[3]=0;
  CHECK(hipMemcpy(dfa,fa,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dfb,fb,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dfc,fc,16,hipMemcpyHostToDevice));
  k_med3<<<1,32>>>(dfa,dfb,dfc,dfo); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(fo,dfo,16,hipMemcpyDeviceToHost));
  printf("v_med3_f32: %g %g %g %g (want 2 2 2 0)\n", fo[0],fo[1],fo[2],fo[3]);

  a[0]=10; b[0]=4; c[0]=5; a[1]=0; b[1]=100; c[1]=7; a[2]=0xffffffff; b[2]=0; c[2]=0; a[3]=5;b[3]=5;c[3]=0;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,c,16,hipMemcpyHostToDevice));
  k_sad<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_sad_u32: %u %u %u %u (want 11 107 4294967295 0)\n", o[0],o[1],o[2],o[3]);

  a[0]=0xabcd1234u; b[0]=8; c[0]=4; a[1]=0xffffffffu; b[1]=32; c[1]=0; a[2]=0x12345678u; b[2]=4; c[2]=3; a[3]=0; b[3]=1; c[3]=0;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,c,16,hipMemcpyHostToDevice));
  k_bfe<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_bfe_u32: %08x %08x %08x %08x (want 00000023 ffffffff 0000000a? 00000000)\n", o[0],o[1],o[2],o[3]);

  a[0]=0xaabbccddu; b[0]=0x11223344u; c[0]=8; a[1]=0xaabbccddu; b[1]=0x11223344u; c[1]=0; a[2]=0x00000001u; b[2]=0; c[2]=1; a[3]=0x12345678; b[3]=0x9abcdef0; c[3]=4;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,c,16,hipMemcpyHostToDevice));
  k_alignbit<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_alignbit_b32: %08x %08x %08x %08x (want 00112233 aabbccdd 00000000? 89abcdef?)\n", o[0],o[1],o[2],o[3]);

  a[0]=0x44332211; b[0]=0x88776655; c[0]=0x01234567; a[1]=0x44332211; b[1]=0x88776655; c[1]=0x76543210; a[2]=0x03020100; b[2]=0x07060504; c[2]=0x01234567; a[3]=0x80000000; b[3]=0; c[3]=0x4;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,c,16,hipMemcpyHostToDevice));
  k_perm<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_perm_b32: %08x %08x %08x %08x\n", o[0],o[1],o[2],o[3]);

  fa[0]=2; fb[0]=3; fc[0]=5; fa[1]=-1; fb[1]=4; fc[1]=0; fa[2]=0.5; fb[2]=-2; fc[2]=1; fa[3]=0; fb[3]=0; fc[3]=7;
  CHECK(hipMemcpy(dfa,fa,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dfb,fb,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dfc,fc,16,hipMemcpyHostToDevice));
  k_mac<<<1,32>>>(dfa,dfb,dfc,dfo); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(fo,dfo,16,hipMemcpyDeviceToHost));
  printf("v_mac_f32: %g %g %g %g (want 11 -4 0 7)\n", fo[0],fo[1],fo[2],fo[3]);

  a[0]=0x1; b[0]=0x2; c[0]=4; a[1]=0x12345678; b[1]=0x9abcdef0; c[1]=8; a[2]=0xdeadbeef; b[2]=0; c[2]=0; a[3]=1; b[3]=2; c[3]=1;
  CHECK(hipMemcpy(da,a,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,b,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,c,16,hipMemcpyHostToDevice));
  k_lshl_or<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
  printf("v_lshl_or_b32: %08x %08x %08x %08x\n", o[0],o[1],o[2],o[3]);

  unsigned mb[8]; unsigned mbout[8];
  for (int i=0;i<8;i++){ mb[i]=0xffffffffu; }
  unsigned addv[8]; for (int i=0;i<8;i++) addv[i]=i;
  CHECK(hipMemcpy(da,mb,32,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,addv,32,hipMemcpyHostToDevice));
  k_mbcnt<<<1,32>>>(da,db,dout); CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(mbout,dout,32,hipMemcpyDeviceToHost));
  printf("v_mbcnt_lo_u32_b32 (mask all 1, add i, threads 0..7): %u %u %u %u %u %u %u %u\n", mbout[0],mbout[1],mbout[2],mbout[3],mbout[4],mbout[5],mbout[6],mbout[7]);

  { unsigned x[4]={0x3c00,0x4000,0xbc00,0x3800}; unsigned y[4]={0x4000,0x3c00,0x3c00,0x4000}; unsigned t[4]={0,0,0,0};
    CHECK(hipMemcpy(da,x,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,y,16,hipMemcpyHostToDevice));
    k_add_f16<<<1,32>>>(da,db,dout); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
    printf("v_add_f16: %08x %08x %08x %08x (want 4200 4200 bc00? 4000? in low half)\n", o[0],o[1],o[2],o[3]); }
  { unsigned x[4]={0x4000,0x3c00,0,0}; unsigned y[4]={0x4200,0x4000,0,0}; unsigned w[4]={0x3c00,0x3c00,0,0};
    CHECK(hipMemcpy(da,x,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,y,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(dc,w,16,hipMemcpyHostToDevice));
    k_fma_f16<<<1,32>>>(da,db,dc,dout); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
    printf("v_fma_f16: %08x %08x (want 4700 lo: 2*3+1=7 -> 4700; 1*2+1=3 -> 4200)\n", o[0],o[1]); }
  { unsigned x[4]={0x3c004000,0xc0003c00,0,0}; unsigned y[4]={0x40003c00,0x3c004000,0,0};
    CHECK(hipMemcpy(da,x,16,hipMemcpyHostToDevice)); CHECK(hipMemcpy(db,y,16,hipMemcpyHostToDevice));
    k_pk_max_f16<<<1,32>>>(da,db,dout); CHECK(hipDeviceSynchronize()); CHECK(hipMemcpy(o,dout,16,hipMemcpyDeviceToHost));
    printf("v_pk_max_f16: %08x %08x (want 40004000 c0004000? hi: max(-2,1)=1=3c00?) -> see\n", o[0],o[1]); }
  return 0;
}
