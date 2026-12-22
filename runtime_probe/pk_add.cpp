// runtime_probe — do the gfx900 instructions the assembler accepts actually RUN?
// Probe #2 on the gfx900 shelf: ask the silicon, not the assembler.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); return 1;} } while(0)

__global__ void k_pk_add(const unsigned* a, const unsigned* b, unsigned* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned x = a[i], y = b[i], z;
  asm volatile("v_pk_add_f16 %0, %1, %2" : "=v"(z) : "v"(x), "v"(y));
  out[i] = z;
}

int main() {
  int n = 4;
  // packed half pairs: little-endian: low half = lane 0, high half = lane 1
  unsigned a[4] = {0x3c003c00u, 0x40003800u, 0x4e005000u, 0xbc00b800u}; // (1,1) (0.5,2) (16384?,?) etc
  unsigned b[4] = {0x3c003c00u, 0x40004000u, 0x3c003c00u, 0x3c003c00u};
  unsigned *da, *db, *dout;
  CHECK(hipMalloc(&da, n*4)); CHECK(hipMalloc(&db, n*4)); CHECK(hipMalloc(&dout, n*4));
  CHECK(hipMemcpy(da, a, n*4, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db, b, n*4, hipMemcpyHostToDevice));
  k_pk_add<<<1, 32>>>(da, db, dout, n);
  CHECK(hipDeviceSynchronize());
  unsigned out[4];
  CHECK(hipMemcpy(out, dout, n*4, hipMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) printf("%08x + %08x -> %08x\n", a[i], b[i], out[i]);
  return 0;
}
