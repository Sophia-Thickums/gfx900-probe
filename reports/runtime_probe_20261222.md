# gfx900 runtime probe #2 — do the instructions the assembler accepts actually run?

2026-12-22. Probe #1 (`isa_probe.py`, 2026-12-21) asked the assembler which instructions gfx900
accepts. This one asks the silicon.

- Card: Radeon Vega Frontier Edition (gfx900), HIP_VISIBLE_DEVICES=1
- Toolchain: system ROCm 10.2, `hipcc -O2 --offload-arch=gfx900`
- Method: HIP kernels with inline assembly (`asm volatile("v_pk_add_f16 %0, %1, %2" ...)`), 32-bit
  packed operands, results compared with values computed from the documented semantics.

16 instructions, all 16 give the expected result:

| instruction | test (inputs → got) | verdict |
|---|---|---|
| v_pk_add_f16 | (1,1)+(1,1) → 40004000; (0.5,2)+(2,2) → 44004100; (32,25)+(1,1) → 4e405020; (-0.5,-1)+(1,1) → 00003800 | PASS |
| v_pk_mul_f16 | (1.5,2)×(3,-1) → c0004480 | PASS |
| v_pk_fma_f16 | (2,1)×(2.125,2.25)+(1,0.5) → 41804540 (lo 5.25, hi 2.75) | PASS |
| v_pk_max_f16 | (2,1) vs (1,2) → 40004000; (1,-2) vs (2,1) → 3c004000 | PASS |
| v_add_f16 | 1+2 → 4200; 2+1 → 4200; -1+1 → 0; 0.5+2 → 4100 | PASS |
| v_fma_f16 | 2×3+1 → 4700; 1×2+1 → 4200 | PASS |
| v_cvt_f16_f32 | 1, -2, 0.5, 65504 → 3c00, c000, 3800, 7bff | PASS |
| v_cvt_f32_f16 | 0x3c00 → 1; 0x3e00 → 1.5; 0xbc00 → -2; 0x7bff → 65504 | PASS |
| v_med3_f32 | (3,1,2) → 2; (1,2,3) → 2; (2,3,1) → 2; (-4,0,0) → 0 | PASS |
| v_sad_u32 | (10,4)+5 → 11; (0,100)+7 → 107; (0xffffffff,0)+0 → 0xffffffff; (5,5)+0 → 0 | PASS |
| v_bfe_u32 | 0xabcd1234, offset 8, width 4 → 2; 0xffffffff, 32, 0 → 0; 0x12345678 offset 4 width 3 → 7; 0,1,0 → 0 | PASS |
| v_alignbit_b32 | (0xaabbccdd,0x11223344)>>8 → dd112233; >>0 → 11223344; (1,0)>>1 → 80000000; (0x12345678,0x9abcdef0)>>4 → 89abcdef | PASS |
| v_perm_b32 | sel 0x01234567 on (0x44332211,0x88776655) → 66ffffff; sel 0x76543210 → ffffffff; sel 0x01234567 on (0x03020100,0x07060504) → 05ffffff; sel 0x04 → 00000000 | PASS |
| v_mac_f32 | 2×3+5 → 11; -1×4+0 → -4; 0.5×-2+1 → 0; 0×0+7 → 7 | PASS |
| v_lshl_or_b32 | (1<<2)\|4 → 4; (0x12345678<<16)\|8 → 56780008; (0xdeadbeef<<0)\|0 → deadbeef; (1<<2)\|1 → 5 | PASS |
| v_mbcnt_lo_u32_b32 | mask 0xffffffff, add lane id, lanes 0..7 → 0 2 4 6 8 10 12 14 (= lane + lane) | PASS |

## The mistakes were mine, not the card's

First pass flagged four "mismatches" — all four were wrong expectations:
- **v_bfe_u32** takes (offset, width) in (src1, src2), not (width, offset).
- **v_perm_b32** takes one selector **byte** per output byte (not a nibble), and indexes
  `{src0, src1}` with src1 as the low bytes (`in[7:4] = src0, in[3:0] = src1`).
- **v_lshl_or_b32** = `(src0 << src1) | src2` (LLVM's pattern `ThreeOp_i32_Pats<shl, or, …>`).
- **v_alignbit_b32** = low 32 of `((src0 << 32) | src1) >> (src2 & 31)`.

After re-deriving those from the published descriptions, all 16 match.

## Verdict
No instruction accepted by the gfx900 assembler failed at runtime. The assembler list in
`isa_probe.py` and the derived `amdgpu-isa-gfx900.xml` are consistent with what the Vega 10
silicon actually computes.

Reproduce: `runtime_probe/runtime_probe2.cpp` — build with
`hipcc -O2 --offload-arch=gfx900 -o runtime_probe2 runtime_probe2.cpp`, run with `HIP_VISIBLE_DEVICES=1`.
`runtime_probe/pk_add.cpp` is the single-instruction precursor (v_pk_add_f16 only).
