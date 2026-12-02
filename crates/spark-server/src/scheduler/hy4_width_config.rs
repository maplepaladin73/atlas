// SPDX-License-Identifier: AGPL-3.0-only

//! Process-static environment configuration for HY4 adaptive width.

use super::{
    ACCEPTANCE_PRIOR_H, ACCEPTANCE_PRIOR_W, PROPOSE_PRIOR_BASE_MS, PROPOSE_PRIOR_DRAFT_MS,
    SERIAL_PRIOR_MS, SPEC_OVERHEAD_PRIOR_MS,
};
use std::sync::OnceLock;

pub(super) fn adaptive_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_HY4_ADAPTIVE_WIDTH").ok().as_deref() != Some("0"))
}

pub(super) fn fixed_width() -> Option<usize> {
    static PINNED: OnceLock<Option<usize>> = OnceLock::new();
    *PINNED.get_or_init(|| {
        std::env::var("ATLAS_HY4_FIXED_WIDTH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&w| w >= 1)
    })
}

pub(super) fn online_cost_fit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_HY4_ONLINE_COST_FIT").ok().as_deref() == Some("1"))
}

pub(super) fn width_zero_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_HY4_WIDTH_ZERO").ok().as_deref() != Some("0"))
}

pub(super) fn probe_interval() -> u32 {
    static INTERVAL: OnceLock<u32> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("ATLAS_HY4_WIDTH_PROBE_SERIAL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(64)
    })
}

pub(super) fn probe_max_interval() -> u32 {
    static INTERVAL: OnceLock<u32> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("ATLAS_HY4_WIDTH_PROBE_SERIAL_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(256)
    })
}

pub(super) fn configured_probe_width() -> usize {
    static WIDTH: OnceLock<usize> = OnceLock::new();
    *WIDTH.get_or_init(|| {
        std::env::var("ATLAS_HY4_WIDTH_PROBE_WIDTH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n <= 8)
            .unwrap_or(1)
    })
}

pub(super) fn acceptance_prior() -> (f32, f32) {
    static PRIOR: OnceLock<(f32, f32)> = OnceLock::new();
    *PRIOR.get_or_init(|| {
        let parsed = std::env::var("ATLAS_HY4_WIDTH_ACCEPTANCE_PRIOR")
            .ok()
            .and_then(|spec| {
                let (h, w) = spec.split_once(',')?;
                let h = h.trim().parse::<f32>().ok()?;
                let w = w.trim().parse::<f32>().ok()?;
                (h.is_finite() && (0.0..=1.0).contains(&h) && w.is_finite() && w > 0.0)
                    .then_some((h, w))
            });
        parsed.unwrap_or((ACCEPTANCE_PRIOR_H, ACCEPTANCE_PRIOR_W))
    })
}

pub(super) fn spec_overhead_ms() -> f64 {
    static MS: OnceLock<f64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ATLAS_HY4_SPEC_OVERHEAD_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(SPEC_OVERHEAD_PRIOR_MS)
    })
}

pub(super) fn width_zero_margin() -> f64 {
    static MARGIN: OnceLock<f64> = OnceLock::new();
    *MARGIN.get_or_init(|| {
        std::env::var("ATLAS_HY4_WIDTH_ZERO_MARGIN")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    })
}

pub(super) fn serial_ms() -> f64 {
    static MS: OnceLock<f64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ATLAS_HY4_SERIAL_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(SERIAL_PRIOR_MS)
    })
}

pub(super) fn propose_prior() -> (f64, f64) {
    static PRIOR: OnceLock<(f64, f64)> = OnceLock::new();
    *PRIOR.get_or_init(|| {
        let parsed = std::env::var("ATLAS_HY4_PROPOSE_PRIOR")
            .ok()
            .and_then(|spec| {
                let (base, draft) = spec.split_once(',')?;
                let base = base.trim().parse::<f64>().ok()?;
                let draft = draft.trim().parse::<f64>().ok()?;
                (base.is_finite() && base > 0.0 && draft.is_finite() && draft >= 0.0)
                    .then_some((base, draft))
            });
        parsed.unwrap_or((PROPOSE_PRIOR_BASE_MS, PROPOSE_PRIOR_DRAFT_MS))
    })
}

pub(super) fn log_enabled() -> bool {
    static LOG: OnceLock<bool> = OnceLock::new();
    *LOG.get_or_init(|| std::env::var("ATLAS_HY4_WIDTH_LOG").ok().as_deref() == Some("1"))
}
