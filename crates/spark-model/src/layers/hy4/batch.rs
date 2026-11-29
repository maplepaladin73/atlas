// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::Result;
use spark_runtime::{
    gpu::{DevicePtr, GpuBackend},
    kernel_args::KernelLaunch,
};

pub const MAX_ROWS: usize = 256;
/// Prefill chunk width: the wide workspace and the expert-FFN batch gate.
/// The expert FFN streams its weights once per chunk, so wider chunks cut
/// per-token weight traffic; attention and Engram still process each chunk
/// in MAX_ROWS slices, and VERIFY keeps using the MAX_ROWS-wide workspace.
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

pub(crate) fn cublaslt_enabled_from(v: Option<&str>) -> bool {
    !matches!(v, Some("0") | Some("false"))
}

fn cublaslt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cublaslt_enabled_from(std::env::var("ATLAS_HY4_CUBLASLT").ok().as_deref()))
}

/// `ATLAS_HY4_PROJ_GEMM_MIN_ROWS`: the smallest batch the Hy4 BF16 projections
/// take the split-K-free workspace-free cuBLASLt tensor-core lane for.
/// Default 16; `0` restores the kernel-only floor (`u32::MAX`). Read once.
pub(crate) fn proj_gemm_min_rows_from(v: Option<&str>) -> u32 {
    match v {
        None => 16,
        Some("0") => u32::MAX,
        Some(s) => s.parse::<u32>().ok().unwrap_or(16).max(1),
    }
}

fn proj_gemm_min_rows() -> u32 {
    static MIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        proj_gemm_min_rows_from(
            std::env::var("ATLAS_HY4_PROJ_GEMM_MIN_ROWS")
                .ok()
                .as_deref(),
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CublasLtPlan {
    /// Contiguous 1-head BF16 projection (`heads == 1`, `xr == k`, `yr == n`, `wr == k`).
    Packed { m: u32, n: u32, k: u32 },
    /// Multi-head or row-strided BF16 projection (`wr == k`, non-overlapping row/head strides).
    Strided {
        m: u32,
        g: u32,
        n: u32,
        k: u32,
        a_stride: u32,
        c_stride: u32,
        a_batch_stride: u32,
        c_batch_stride: u32,
    },
}

/// Evaluates whether a `batch::gemm` call is eligible for the split-K-free,
/// workspace-free cuBLASLt BF16 fast path.
///
/// Guards:
/// - `cublaslt_on`: `ATLAS_HY4_CUBLASLT` enabled
/// - `kind == 0` (BF16 weights) and `float_out == 0` (BF16 output; keeps
///   `float_out == 1` router GEMMs off cuBLASLt so `ATLAS_HY4_ROUTER_MMA`
///   stays opt-in)
/// - `!has_bias_or_scale`: `buffers[2]` is null
/// - `rows >= min_rows` (`ATLAS_HY4_PROJ_GEMM_MIN_ROWS`, default 16)
/// - `wr == k` (contiguous `[n, k]` weight rows per head)
pub(crate) fn cublaslt_plan(
    dimensions: [usize; 9],
    flags: [u32; 2],
    has_bias_or_scale: bool,
    cublaslt_on: bool,
    min_rows: u32,
) -> Option<CublasLtPlan> {
    let [n, k, rows, heads, xh, yh, xr, yr, wr] = dimensions;
    let [kind, float_out] = flags;
    if !cublaslt_on || kind != 0 || float_out != 0 || has_bias_or_scale {
        return None;
    }
    let m = u32::try_from(rows).ok()?;
    let g = u32::try_from(heads).ok()?;
    let n32 = u32::try_from(n).ok()?;
    let k32 = u32::try_from(k).ok()?;
    if m < min_rows || m == 0 || g == 0 || n32 == 0 || k32 == 0 || wr != k {
        return None;
    }
    if g == 1 && xr == k && yr == n {
        return Some(CublasLtPlan::Packed { m, n: n32, k: k32 });
    }
    let a_stride = u32::try_from(xr).ok()?;
    let c_stride = u32::try_from(yr).ok()?;
    let a_batch_stride = if g == 1 { k32 } else { u32::try_from(xh).ok()? };
    let c_batch_stride = if g == 1 { n32 } else { u32::try_from(yh).ok()? };
    if u64::from(a_batch_stride) < u64::from(k32)
        || u64::from(a_stride) < u64::from(g - 1) * u64::from(a_batch_stride) + u64::from(k32)
        || u64::from(c_batch_stride) < u64::from(n32)
        || u64::from(c_stride) < u64::from(g - 1) * u64::from(c_batch_stride) + u64::from(n32)
    {
        return None;
    }
    Some(CublasLtPlan::Strided {
        m,
        g,
        n: n32,
        k: k32,
        a_stride,
        c_stride,
        a_batch_stride,
        c_batch_stride,
    })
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
    if let Some(plan) = cublaslt_plan(
        dimensions,
        flags,
        !buffers[2].is_null(),
        cublaslt_enabled(),
        proj_gemm_min_rows(),
    ) {
        let lt_res = match plan {
            CublasLtPlan::Packed { m, n, k } => {
                spark_runtime::cublaslt::bf16_gemm_act_weight_t_in_order_no_workspace(
                    buffers[0].0,
                    buffers[1].0,
                    buffers[3].0,
                    [m, n, k],
                    stream,
                )
            }
            CublasLtPlan::Strided {
                m,
                g,
                n,
                k,
                a_stride,
                c_stride,
                a_batch_stride,
                c_batch_stride,
            } => spark_runtime::cublaslt::bf16_grouped_gemm_act_weight_t_strided_in_order(
                buffers[0].0,
                buffers[1].0,
                buffers[3].0,
                m,
                g,
                n,
                k,
                a_stride,
                c_stride,
                a_batch_stride,
                c_batch_stride,
                stream,
            ),
        };
        let lt_ok = lt_res.unwrap_or_else(|e| {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(
                    "hy4 prefill cuBLASLt lane unavailable ({e}); falling back to Hy4 kernels"
                );
            }
            false
        });
        if lt_ok {
            return Ok(());
        }
    }
    // Tensor-core paths gated by ATLAS_HY4_LINEAR_MMA=1: fp8-e4m3 weights
    // decode to bf16 in-kernel (numerics identical to the GEMV, bf16
    // output only), and bf16 weights run mma directly. Requires K%32;
    // crossover vs the GEMV is rows~32 on GB10 (kernel bench), so decode
    // stays on the GEMV.
    // The fp32 router GEMM (the only float_out==1 caller) stays on the
    // scalar GEMV by default because fp32 accumulation order flips top-k
    // expert ties (parity break). ATLAS_HY4_ROUTER_MMA=1 opts it into the
    // same bf16 mma kernel with fp32 accumulate and fp32 logits output —
    // top-k selection still reads fp32 logits, unchanged — accepting
    // top-k drift for prefill speed evals.
    let linear_mma = std::env::var("ATLAS_HY4_LINEAR_MMA").ok().as_deref() == Some("1");
    let router_mma = std::env::var("ATLAS_HY4_ROUTER_MMA").ok().as_deref() == Some("1");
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
    use spark_runtime::gpu::mock::MockGpuBackend;

    #[test]
    fn proj_gemm_threshold_and_cublaslt_knob_resolution() {
        assert_eq!(proj_gemm_min_rows_from(None), 16);
        assert_eq!(proj_gemm_min_rows_from(Some("0")), u32::MAX);
        assert_eq!(proj_gemm_min_rows_from(Some("16")), 16);
        assert_eq!(proj_gemm_min_rows_from(Some("3")), 3);
        assert_eq!(proj_gemm_min_rows_from(Some("8192")), 8192);
        assert_eq!(proj_gemm_min_rows_from(Some("not-a-number")), 16);

        assert!(cublaslt_enabled_from(None));
        assert!(cublaslt_enabled_from(Some("1")));
        assert!(cublaslt_enabled_from(Some("true")));
        assert!(!cublaslt_enabled_from(Some("0")));
        assert!(!cublaslt_enabled_from(Some("false")));
    }

    #[test]
    fn cublaslt_plan_covers_packed_strided_and_multihead_and_rejects_unsafe_shapes() {
        // 1. Contiguous 1-head BF16 projection -> Packed
        assert_eq!(
            cublaslt_plan(
                [4096, 3072, 32, 1, 0, 0, 3072, 4096, 3072],
                [0, 0],
                false,
                true,
                16
            ),
            Some(CublasLtPlan::Packed {
                m: 32,
                n: 4096,
                k: 3072,
            })
        );

        // 2. TP2 qa/kva into share (heads == 1, yr = stride > n) -> Strided(g = 1)
        assert_eq!(
            cublaslt_plan(
                [768, 3072, 32, 1, 0, 0, 3072, 1056, 3072],
                [0, 0],
                false,
                true,
                16
            ),
            Some(CublasLtPlan::Strided {
                m: 32,
                g: 1,
                n: 768,
                k: 3072,
                a_stride: 3072,
                c_stride: 1056,
                a_batch_stride: 3072,
                c_batch_stride: 768,
            })
        );

        // 3. Multi-head wk (q_absorb): N=512, K=192, heads=16, xh=256, yh=576 -> Strided
        assert_eq!(
            cublaslt_plan(
                [512, 192, 64, 16, 256, 576, 16 * 256, 16 * 576, 192],
                [0, 0],
                false,
                true,
                16
            ),
            Some(CublasLtPlan::Strided {
                m: 64,
                g: 16,
                n: 512,
                k: 192,
                a_stride: 16 * 256,
                c_stride: 16 * 576,
                a_batch_stride: 256,
                c_batch_stride: 576,
            })
        );

        // 4. Multi-head wv (value extract): N=256, K=512, heads=16, xh=512, yh=256 -> Strided
        assert_eq!(
            cublaslt_plan(
                [256, 512, 64, 16, 512, 256, 16 * 512, 16 * 256, 512],
                [0, 0],
                false,
                true,
                16
            ),
            Some(CublasLtPlan::Strided {
                m: 64,
                g: 16,
                n: 256,
                k: 512,
                a_stride: 16 * 512,
                c_stride: 16 * 256,
                a_batch_stride: 512,
                c_batch_stride: 256,
            })
        );

        // 5. Rejects: disabled knob, below min_rows, FP8 (kind=1), router (float_out=1), bias/scale present
        let base = [4096, 3072, 32, 1, 0, 0, 3072, 4096, 3072];
        assert_eq!(cublaslt_plan(base, [0, 0], false, false, 16), None);
        assert_eq!(cublaslt_plan(base, [0, 0], false, true, 64), None);
        assert_eq!(cublaslt_plan(base, [1, 0], false, true, 16), None);
        assert_eq!(cublaslt_plan(base, [0, 1], false, true, 16), None);
        assert_eq!(cublaslt_plan(base, [0, 0], true, true, 16), None);

        // 6. Rejects: TP2 Engram column-sliced weight (`wr != k`) and overlapping row/head strides
        assert_eq!(
            cublaslt_plan(
                [3072, 768, 32, 1, 0, 0, 768, 12288, 1536],
                [0, 0],
                false,
                true,
                16
            ),
            None
        );
        assert_eq!(
            cublaslt_plan(
                [768, 3072, 32, 1, 0, 0, 3072, 512, 3072],
                [0, 0],
                false,
                true,
                16
            ),
            None
        );
        assert_eq!(
            cublaslt_plan(
                [512, 192, 64, 16, 128, 576, 16 * 256, 16 * 576, 192],
                [0, 0],
                false,
                true,
                16
            ),
            None
        );
    }

    #[test]
    fn batch_lane_uses_only_in_order_no_workspace_and_falls_back_cleanly() {
        let src = include_str!("batch.rs")
            .splitn(2, "#[cfg(test)]")
            .next()
            .unwrap();
        assert!(src.contains("bf16_gemm_act_weight_t_in_order_no_workspace"));
        assert!(src.contains("bf16_grouped_gemm_act_weight_t_strided_in_order"));
        assert!(!src.contains("bf16_gemm_act_weight_t("));
        assert!(!src.contains("bf16_grouped_gemm_act_weight_t("));

        // Under CI GPU stubs, cuBLASLt is unavailable (`Ok(false)` or `Err`),
        // so both packed and strided calls fall back to `hy4_batch_linear`.
        let gpu = MockGpuBackend::new();
        linear(
            &gpu,
            [DevicePtr(16), DevicePtr(32), DevicePtr::NULL, DevicePtr(64)],
            [128, 64, 32],
            [0, 0],
            0,
        )
        .unwrap();
        gemm(
            &gpu,
            [DevicePtr(16), DevicePtr(32), DevicePtr::NULL, DevicePtr(64)],
            [512, 192, 32, 4, 256, 576, 4 * 256, 4 * 576, 192],
            [0, 0],
            0,
        )
        .unwrap();
        assert_eq!(gpu.launch_count(), 2);
    }
}
