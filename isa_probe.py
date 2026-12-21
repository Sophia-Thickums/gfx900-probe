#!/usr/bin/env python3
"""isa_probe.py — which AMDGPU instructions the gfx900 assembler accepts, gfx900 vs gfx906.

Probe shelf #1 (2026-12-21): "what does the Vega 10 silicon actually get" — the public
LLVM/ROCm assembler is the arbiter here (gfx900 has no public machine-readable ISA).
"""
import subprocess, tempfile, os, sys

CLANG = "/home/mr_misfit/therock-gfx900/.venv/bin/amdclang"

# name -> assembly line (minimal legal operands)
INSTS = {
    "v_dot2_f32_f16":      "v_dot2_f32_f16 v0, v1, v2, v0",
    "v_dot4_i32_i8":       "v_dot4_i32_i8 v0, v1, v2, v0",
    "v_dot8_i32_i4":       "v_dot8_i32_i4 v0, v1, v2, v0",
    "v_pk_add_f16":        "v_pk_add_f16 v1, v2, v3",
    "v_pk_mul_f16":        "v_pk_mul_f16 v1, v2, v3",
    "v_pk_fma_f16":        "v_pk_fma_f16 v1, v2, v3, v4",
    "v_pk_max_f16":        "v_pk_max_f16 v1, v2, v3",
    "v_add_f16":           "v_add_f16 v1, v2, v3",
    "v_fma_f16":           "v_fma_f16 v1, v2, v3, v4",
    "v_mac_f32":           "v_mac_f32 v1, v2, v3",
    "v_cvt_f16_f32":       "v_cvt_f16_f32_e32 v1, v2",
    "v_cvt_f32_f16":       "v_cvt_f32_f16_e32 v1, v2",
    "v_med3_f32":          "v_med3_f32 v1, v2, v3, v4",
    "v_perm_b32":          "v_perm_b32 v1, v2, v3, v4",
    "v_alignbit_b32":      "v_alignbit_b32 v1, v2, v3, v4",
    "v_bfe_u32":           "v_bfe_u32 v1, v2, v3, v4",
    "v_mbcnt_lo_u32_b32":  "v_mbcnt_lo_u32_b32 v1, v2, v3",
    "v_lerp_u8":           "v_lerp_u8 v1, v2, v3",
    "v_lshl_or_b32":       "v_lshl_or_b32 v1, v2, v3, v4",
    "v_sad_u32":           "v_sad_u32 v1, v2, v3, v4",
    "ds_read_b32":         "ds_read_b32 v1, v2",
    "global_load_dword":   "global_load_dword v1, v2, off",
    "s_memtime":           "s_memtime s[0:1]",
    "v_fma_mixlo_f16":     "v_fma_mixlo_f16 v1, v2, v3, v4",
}


def assembles(inst, mcpu):
    src = ".text\n" + inst + "\n"
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "t.s"); o = os.path.join(d, "t.o")
        open(s, "w").write(src)
        r = subprocess.run([CLANG, "-x", "assembler", "-target", "amdgcn-amd-amdhsa",
                            f"-mcpu={mcpu}", "-c", s, "-o", o],
                           capture_output=True, text=True)
        return r.returncode == 0


def main():
    rows = []
    for name, line in INSTS.items():
        a = assembles(line, "gfx900")
        b = assembles(line, "gfx906")
        rows.append((name, "yes" if a else "no", "yes" if b else "no"))
    w = max(len(r[0]) for r in rows)
    print(f"{'instruction':{w}}  gfx900  gfx906")
    for n, a, b in rows:
        print(f"{n:{w}}  {a:6}  {b:6}")
    out = pathlib.Path(__file__).resolve().parent / "reports" / "isa_probe_20261221.md"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as fh:
        fh.write("# gfx900 ISA probe — assembler accept/reject (2026-12-21)\n\n")
        fh.write("`amdclang` (ROCm llvm-project a8cc917) -x assembler -mcpu=gfx900 vs gfx906\n\n")
        fh.write(f"| instruction | gfx900 | gfx906 |\n|---|---|---|\n")
        for n, a, b in rows:
            fh.write(f"| {n} | {a} | {b} |\n")
    print("wrote", out)


if __name__ == "__main__":
    import pathlib
    main()
