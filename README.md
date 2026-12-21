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
