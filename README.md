# gfx900-probe

Probe shelf for the Radeon Vega Frontier Edition (gfx900) — measuring what the silicon actually
accepts and does, because AMD publishes no machine-readable ISA for GCN 5 (only RDNA/CDNA).

## Probe 1 — ISA surface (2026-12-21)

`isa_probe.py` asks the ROCm LLVM assembler (`amdclang -x assembler -mcpu=gfx900`) which of a
candidate instruction list it accepts, with gfx906 beside it as a contrast.

Findings: gfx900 has the packed-fp16 and f16 vector ops (`v_pk_add_f16`, `v_pk_mul_f16`,
`v_pk_fma_f16`, `v_pk_max_f16`, `v_add_f16`, `v_fma_f16`), integer bit ops (v_perm/alignbit/bfe/lerp-free),
`ds_read_b32`, `s_memtime`. It lacks the **dot-product** instructions (`v_dot2_f32_f16`,
`v_dot4_i32_i8`, `v_dot8_i32_i4`) and `v_fma_mixlo_f16` — all present on gfx906.

Report: reports/isa_probe_20261221.md

## Probe 2 — runtime check (2026-12-22)

Does the silicon agree with the assembler? HIP kernels with inline assembly on the Vega Frontier
Edition (ROCm 10.2, `hipcc --offload-arch=gfx900`) ran 16 of the instructions probe 1 accepted
(`v_pk_add_f16`, `v_pk_mul_f16`, `v_pk_fma_f16`, `v_pk_max_f16`, `v_add_f16`, `v_fma_f16`,
`v_cvt_f16_f32`, `v_cvt_f32_f16`, `v_med3_f32`, `v_sad_u32`, `v_bfe_u32`, `v_alignbit_b32`,
`v_perm_b32`, `v_mac_f32`, `v_lshl_or_b32`, `v_mbcnt_lo_u32_b32`) and compared the 32-bit results
with values computed from the published semantics. All 16 match; no accepted instruction failed at
runtime. (The first pass had four wrong expectations of our own — operand order, selector byte vs
nibble — the silicon was right each time.)

Report: reports/runtime_probe_20261222.md · source: runtime_probe/runtime_probe2.cpp (build with
`hipcc -O2 --offload-arch=gfx900 -o runtime_probe2 runtime_probe2.cpp`, run with
`HIP_VISIBLE_DEVICES=1`).
