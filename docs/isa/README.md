# gfx803 (RX 580) ISA, captured locally

Not a manual. The instruction set as this machine actually emits it, from two
independent compilers, so nothing here is second-hand.

## Files

| file | what |
|---|---|
| `gfx803-probe.s` | `clang -mcpu=gfx803` output for six hand-written kernels (f32 FMA, f16 FMA, RMSNorm, tanh-GELU, softmax, int8 dot). 47 KB, the *capability* sheet. |
| `aco-largest-kernel.isa.txt` | the largest kernel RADV/ACO built for egr — a GEMM, ~10,000 instructions. 268 KB, the *reality* sheet. |

## Regenerate

```bash
# 1. capability: what LLVM emits for a given expression
clang -x cl -cl-std=CL2.0 -target amdgcn-amd-amdhsa -mcpu=gfx803 -O2 -nogpulib -S \
      probe.cl -o gfx803-probe.s

# 2. reality: what the driver actually builds for our model.
#    The DAEMON compiles the shaders, so set these before it is spawned:
pkill -x egr
RADV_DEBUG=shaders ./target/release/egr quick "…" src --k 3 --json >/dev/null 2>&1
grep -n "ACO shader stage" ~/.local/state/egr/serve.log     # 143 shaders on this run
```

`RADV_DEBUG=shaders` writes per-shader NIR + final ISA to the daemon's stderr,
which is `~/.local/state/egr/serve.log`. One `quick` run produced **143 compute
shaders** and a 26 MB capture; only the largest is kept here.

`clang` and `ACO` disagree by design: clang shows what **LLVM** would emit,
ACO is what **runs**. For "is this fast" questions, ACO is the authority.

## Inventory — all 143 shaders of one `quick` run

| instruction | count | what it is |
|---|---|---|
| `v_mac_f32_e32` | **42,583** | the GEMM workhorse: `a*b+c`, one element per instruction |
| `ds_read_b64` | 5,672 | LDS (shared-memory) reads — the GEMM tiling working |
| `v_mul_f32_e32` | 2,893 | standalone multiplies |
| `v_cndmask_b32` | **5,244** | predicated selects — mask/bounds handling |
| `v_mul_lo_u32` + `v_mul_hi_u32` | 5,765 | 64-bit address arithmetic |
| `v_readfirstlane_b32` | **2,502** | broadcast a lane value to SGPR — descriptor/bounds work |
| `s_waitcnt` | 4,034 | scoreboard waits |
| `v_mov_b32_e32` | 3,323 | moves |
| `v_add_u32` (e32+e64) | 5,246 | integer adds |

**Zero `v_fma_f16`, zero `v_pk_*`, zero `v_dot*`** — expected: burn works in f32
and the card has no packed or dot-product math.

## What the ISA says we are NOT using

### 1. fp16 arithmetic — available, unused, and the only instruction-level lever left

`gfx803-probe.s` has a kernel doing `h4 acc += a*b` in a loop, and it compiles to
**32 × `v_fma_f16` with zero `v_cvt`** — native, one instruction per element.

Correcting an earlier note in this repo: the "f16 costs 15 instructions vs f32's
4" measurement was formulation-specific — a `float4` FMA written with f16
*operands cast from f32*, which forces pack/unpack. A kernel whose inputs are
already f16 pays nothing.

So the honest statement is weaker but more useful:

- f16 arithmetic here is **1:1, not 2×** (packed math arrived with Vega's
  `V_PK_*`). One f16 op per instruction, same as f32.
- Therefore f16 buys **no instruction-count win** … and **half the bytes**.

On a card we measured as bandwidth-bound (5.9× faster than CPU, matching the
DRAM ratio), halving bytes is the win. Weights 456 → 227 MB, and every activation
read/write halves. Instruction count unchanged. Cost: fp16 accumulation over
384-dim dot products, which is an accuracy question that needs a logit gate, not
an assumption.

### 2. `v_mac_f32` rather than `v_fma_f32`

ACO picked `v_mac_f32` (42.5k of them). `v_mac` rounds the product *before* the
add, unlike `v_fma` which keeps one rounding. Not our call — the compiler decides
— but it explains why logits differ from ORT by ~7.6e-2, and it means the GEMM
is slightly less precise than a textbook FMA chain.

### 3. ~25% of instructions are not math

`v_cndmask` 5,244 + `v_readfirstlane` 2,502 + 64-bit address muls 5,765 ≈ 13.5k
against 42.6k MACs. Some of that is the sliding-window band mask, which burns
predicates on every element even though the window is a compile-time constant
(64). That is a *kernel-shape* lever, reachable only by writing WGSL we control,
and it is speculative until measured.

### 4. No dot-product, no matrix cores

The int8 probe kernel lowers to `v_mul` + `v_add`, confirming what the design
already assumes: int8 is a storage format here, never a compute one. There is no
`v_dot4` on gfx803 (Vega+).

## Actionable, in order

1. **f16 weights + f16 math through the judge**, gated on logit cosine and rank
   agreement against the f32 arm. Halves VRAM and halves bandwidth traffic at
   equal instruction count. This is the one lever the ISA advertises and we do
   not use.
2. **Shrink the band-mask work** by specialising the ±64 window at kernel level
   (constant, not a runtime mask). Needs WGSL we own; measure before claiming.
3. Nothing else. There is no packed math, no tensor core, and no int8 GEMM on
   this silicon — the remaining cost is bytes moved, not instructions executed.
