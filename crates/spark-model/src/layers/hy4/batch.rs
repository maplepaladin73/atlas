// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::Result;
use spark_runtime::{
    gpu::{DevicePtr, GpuBackend},
    kernel_args::KernelLaunch,
};

pub const MAX_ROWS: usize = 256;
pub const SWA_TILE_ROWS: usize = 64;
pub const VERIFY_TILE_ROWS: usize = 8;

/// Prefill chunk width: the wide workspace and the expert-FFN/attention/Engram
/// batch gate. Weights and collectives run once per chunk instead of per
/// MAX_ROWS slice, while VERIFY keeps using the MAX_ROWS-wide workspace.
/// ATLAS_HY4_PREFILL_ROWS overrides the width at startup (default 1024) so
/// chunk-width sweeps do not need a rebuild per width.
pub fn prefill_rows() -> usize {
    static WIDTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIDTH.get_or_init(|| {
        let rows = match std::env::var("ATLAS_HY4_PREFILL_ROWS") {
            Ok(v) => v
                .parse::<usize>()
                .expect("ATLAS_HY4_PREFILL_ROWS must be an integer"),
            Err(_) => 1024,
        };
        // The expert batching tiles in 64-row blocks and the workspace must
        // hold at least one MAX_ROWS slice; 8192 matches the ling driver cap.
        assert!(
            rows >= MAX_ROWS && rows.is_multiple_of(64) && rows <= 8192,
            "ATLAS_HY4_PREFILL_ROWS must be a multiple of 64 in [256, 8192], got {rows}"
        );
        rows
    })
}

pub(crate) fn linear_mma_from_env(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `ATLAS_HY4_LINEAR_MMA`: tensor-core BF16/FP8 batch linear projections
/// (`hy4_batch_linear_mma` / `hy4_batch_linear_bf16_mma[_bias]`). Graduated
/// default ON (2026-11-29 GB10 TP2=2 audit); `ATLAS_HY4_LINEAR_MMA=0`
/// restores the scalar `hy4_batch_linear` fallback for off-tests. Read once.
pub(crate) fn linear_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| linear_mma_from_env(std::env::var("ATLAS_HY4_LINEAR_MMA").ok().as_deref()))
}

pub(crate) fn expert_mma_from_env(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `ATLAS_HY4_EXPERT_MMA`: native-FP4 (`mxf4nvf4`) tensor-core expert FFN
/// (`hy4_expert_quantize` + `hy4_batch_expert_mma`) for `rows >= 32`.
/// Graduated default ON (2026-11-29 GB10 TP2=2 audit);
/// `ATLAS_HY4_EXPERT_MMA=0` restores `hy4_batch_expert`. Read once.
pub(crate) fn expert_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| expert_mma_from_env(std::env::var("ATLAS_HY4_EXPERT_MMA").ok().as_deref()))
}

pub(crate) fn mla_mma_from_env(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `ATLAS_HY4_MLA_MMA`: tensor-core absorbed-MLA batch attention
/// (`hy4_mla_batch_partial_mma`, heads <= 32, ~99 KiB dynamic smem).
/// Graduated default ON (2026-11-29 GB10 TP2=2 audit);
/// `ATLAS_HY4_MLA_MMA=0` restores scalar `hy4_mla_batch_partial`. Read once.
pub(crate) fn mla_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mla_mma_from_env(std::env::var("ATLAS_HY4_MLA_MMA").ok().as_deref()))
}

pub(crate) fn router_mma_from_env(v: Option<&str>) -> bool {
    v == Some("1")
}

/// `ATLAS_HY4_ROUTER_MMA`: opt-in tensor-core router GEMM (`float_out == 1`).
/// Kept default OFF (`== "1"` only): FP32 accumulation order in the BF16 MMA
/// kernel can flip top-k expert ties on near-equal router logits (Report P1 #5).
/// Read once.
pub(crate) fn router_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| router_mma_from_env(std::env::var("ATLAS_HY4_ROUTER_MMA").ok().as_deref()))
}

/// Packed-context prefill gate (`ATLAS_HY4_PACKED_PREFILL`, default enabled).
/// Setting `ATLAS_HY4_PACKED_PREFILL=0` restores legacy 256-row attention
/// sub-chunking and 8-row SWA causal tiles for A/B comparisons.
pub fn packed_prefill() -> bool {
    std::env::var("ATLAS_HY4_PACKED_PREFILL").ok().as_deref() != Some("0")
}

/// Maximum rows processed in a single `AttentionCache::forward_batch` call.
pub fn attn_batch_rows() -> usize {
    if packed_prefill() {
        prefill_rows().max(MAX_ROWS)
    } else {
        MAX_ROWS
    }
}

/// Attention chunk width for `AttentionCache::forward`: full `prefill_rows()`
/// during prefill, or `MAX_ROWS` while speculative prefix capture is active.
pub fn attn_chunk_rows(prefix_capturing: bool) -> usize {
    if prefix_capturing {
        MAX_ROWS
    } else {
        attn_batch_rows()
    }
}

/// SWA causal tile width (`ATLAS_HY4_SWA_TILE_ROWS`, default 64).
pub fn swa_tile_rows() -> usize {
    if !packed_prefill() {
        return VERIFY_TILE_ROWS;
    }
    match std::env::var("ATLAS_HY4_SWA_TILE_ROWS") {
        Ok(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&r| r > 0 && r <= prefill_rows().max(MAX_ROWS))
            .unwrap_or(SWA_TILE_ROWS),
        Err(_) => SWA_TILE_ROWS,
    }
}

pub(crate) fn gemm(
    gpu: &dyn GpuBackend,
    buffers: [DevicePtr; 4],
    dimensions: [usize; 9],
    flags: [u32; 2],
    stream: u64,
) -> Result<()> {
    let [n, k, rows, heads, ..] = dimensions;
    let [kind, float_out] = flags;
    // Tensor-core paths (ATLAS_HY4_LINEAR_MMA, default on; =0 disables):
    // fp8-e4m3 weights decode to bf16 in-kernel (numerics identical to the
    // GEMV, bf16 output only), and bf16 weights run mma directly. Requires
    // K%32; crossover vs the GEMV is rows~32 on GB10 (kernel bench), so
    // decode stays on the GEMV.
    // The fp32 router GEMM (the only float_out==1 caller) stays on the
    // scalar GEMV by default because fp32 accumulation order flips top-k
    // expert ties (parity break). ATLAS_HY4_ROUTER_MMA=1 opts it into the
    // same bf16 mma kernel with fp32 accumulate and fp32 logits output.
    let linear_mma = linear_mma();
    let router_mma = router_mma();
    let mma_fp8 = kind == 1 && float_out == 0 && linear_mma;
    let mma_bf16 = kind == 0 && float_out == 0 && linear_mma;
    let mma_router = kind == 0 && float_out == 1 && router_mma;
    if (mma_fp8 || mma_bf16 || mma_router) && k % 32 == 0 && rows >= 32 {
        let name = if mma_fp8 {
            "hy4_batch_linear_mma"
        } else if buffers[2].is_null() {
            "hy4_batch_linear_bf16_mma"
        } else {
            "hy4_batch_linear_bf16_mma_bias"
        };
        let mut launch = KernelLaunch::new(gpu, gpu.op_cache().kernel(gpu, "hy4_ffn", name)?)
            .grid([
                n.div_ceil(128) as u32,
                rows.div_ceil(64) as u32,
                heads as u32,
            ])
            .block([256, 1, 1]);
        for ptr in buffers {
            launch = launch.arg_ptr(ptr);
        }
        for n in dimensions {
            launch = launch.arg_u32(u32::try_from(n)?);
        }
        if mma_bf16 || mma_router {
            launch = launch.arg_u32(float_out);
        }
        return launch.launch(stream);
    }
    let mut launch = KernelLaunch::new(
        gpu,
        gpu.op_cache().kernel(gpu, "hy4_ffn", "hy4_batch_linear")?,
    )
    .grid([n.div_ceil(8) as u32, rows.div_ceil(8) as u32, heads as u32])
    .block([256, 1, 1]);
    for ptr in buffers {
        launch = launch.arg_ptr(ptr);
    }
    for n in dimensions {
        launch = launch.arg_u32(u32::try_from(n)?);
    }
    for flag in flags {
        launch = launch.arg_u32(flag);
    }
    launch.launch(stream)
}

pub(crate) fn linear(
    gpu: &dyn GpuBackend,
    buffers: [DevicePtr; 4],
    dimensions: [usize; 3],
    flags: [u32; 2],
    stream: u64,
) -> Result<()> {
    let [n, k, rows] = dimensions;
    gemm(gpu, buffers, [n, k, rows, 1, 0, 0, k, n, k], flags, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_mma_defaults_graduate_linear_expert_and_mla_while_keeping_router_opt_in() {
        assert_eq!(prefill_rows(), 1024);
        assert!(prefill_rows() >= 512 && prefill_rows() > MAX_ROWS);
        for f in [linear_mma_from_env, expert_mma_from_env, mla_mma_from_env] {
            assert!(f(None));
            assert!(f(Some("1")));
            assert!(f(Some("true")));
            assert!(!f(Some("0")));
        }
        assert!(!router_mma_from_env(None));
        assert!(!router_mma_from_env(Some("0")));
        assert!(!router_mma_from_env(Some("true")));
        assert!(router_mma_from_env(Some("1")));
        assert!(linear_mma());
        assert!(expert_mma());
        assert!(mla_mma());
        assert!(!router_mma());
    }
}
