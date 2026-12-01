// SPDX-License-Identifier: AGPL-3.0-only

//! Adaptive DFly draft depth for the HY4 ngram lane
//! (`ATLAS_HY4_ADAPTIVE_WIDTH`, default ON; `=0` pins `--num-drafts`).
//!
//! A verify step's cost on HY4 grows with its rows — every row routes to
//! sixteen experts and the MoE trunk is bound by reading their weights — so
//! a fixed draft depth over-verifies unpredictable text and under-verifies
//! predictable text (counting, code, JSON). Each sequence already keeps a
//! decayed per-position conditional-acceptance estimator
//! (`dflash_width::DraftSurvival`, shared with the GLM lane); this module
//! prices each candidate width by the measured cost of a verify row and
//! picks the width maximizing expected emitted tokens per millisecond.
//!
//! The cost model is measured online rather than guessed: a decayed
//! least-squares fit of verify-step milliseconds over verify rows, fed by
//! the scheduler's own per-step timing (`verify_us`), seeded with a prior of
//! 55 ms + 7.4 ms/row measured on the production TP2 pair (2026-12-01
//! prose width sweep) and replaced by live samples within a few dozen
//! verifies. Solo steps fit the whole pass; batched steps fit the joint
//! pass once (total rows), and each lane's width is then scored against its
//! cost share — the fixed part divided across the lanes sharing the pass.
//!
//! `ATLAS_HY4_FIXED_WIDTH=w` pins the width instead (cost sweeps), and
//! `ATLAS_HY4_WIDTH_LOG=1` traces the fit and each width decision.

use super::dflash_width::{DraftSurvival, MAX_DRAFTS};
use std::sync::{Mutex, OnceLock};

/// Drafts a verify may carry past the anchor row: the DFly wire protocol
/// caps `count` at 8, but the survival estimator tracks [`MAX_DRAFTS`]
/// positions, so the adaptive width is bounded by both.
pub(crate) fn width_cap() -> usize {
    MAX_DRAFTS.min(8)
}

fn adaptive_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_HY4_ADAPTIVE_WIDTH").ok().as_deref() != Some("0"))
}

fn fixed_width() -> Option<usize> {
    static PINNED: OnceLock<Option<usize>> = OnceLock::new();
    *PINNED.get_or_init(|| {
        std::env::var("ATLAS_HY4_FIXED_WIDTH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&w| w >= 1)
    })
}

fn log_enabled() -> bool {
    static LOG: OnceLock<bool> = OnceLock::new();
    *LOG.get_or_init(|| std::env::var("ATLAS_HY4_WIDTH_LOG").ok().as_deref() == Some("1"))
}

/// Decayed least-squares fit of verify milliseconds over verify rows.
/// Seeded with a prior of 55 ms fixed + 7.4 ms/row, the timing-off TP2
/// production fit measured across widths 1–5 on 2026-12-01; live samples
/// replace the prior within a few dozen verifies at decay 0.98.
struct CostFit {
    w: f64,
    sx: f64,
    sxx: f64,
    sy: f64,
    sxy: f64,
}

const DECAY: f64 = 0.98;
const PRIOR_BASE_MS: f64 = 55.0;
const PRIOR_ROW_MS: f64 = 7.4;

impl CostFit {
    fn seeded() -> Self {
        let mut fit = Self {
            w: 0.0,
            sx: 0.0,
            sxx: 0.0,
            sy: 0.0,
            sxy: 0.0,
        };
        for rows in 1..=8 {
            fit.add(rows as f64, PRIOR_BASE_MS + PRIOR_ROW_MS * rows as f64);
        }
        fit
    }
    fn add(&mut self, x: f64, y: f64) {
        self.w = self.w * DECAY + 1.0;
        self.sx = self.sx * DECAY + x;
        self.sxx = self.sxx * DECAY + x * x;
        self.sy = self.sy * DECAY + y;
        self.sxy = self.sxy * DECAY + x * y;
    }
    /// Fitted `(fixed_ms, per_row_ms)`, clamped to physically sane bounds.
    fn coefficients(&self) -> (f64, f64) {
        let denom = self.sxx - self.sx * self.sx / self.w;
        if denom <= 1e-9 {
            return (PRIOR_BASE_MS, PRIOR_ROW_MS);
        }
        let slope = (self.sxy - self.sx * self.sy / self.w) / denom;
        let intercept = (self.sy - slope * self.sx) / self.w;
        (intercept.clamp(10.0, 500.0), slope.clamp(0.1, 30.0))
    }
}

fn fit() -> &'static Mutex<CostFit> {
    static FIT: OnceLock<Mutex<CostFit>> = OnceLock::new();
    FIT.get_or_init(|| Mutex::new(CostFit::seeded()))
}

/// Record one measured verify step: `rows` verified rows costing `ms`.
/// Batched verifies are recorded once with their total rows; solo verifies
/// with their width. Rows past the width cap still price the fit — the
/// regression only needs (rows, cost) pairs, not speculation geometry.
pub(crate) fn record_verify_cost(rows: usize, ms: f64) {
    if rows == 0 || !ms.is_finite() || ms <= 0.0 {
        return;
    }
    let mut fit = fit().lock().unwrap();
    fit.add(rows as f64, ms);
    if log_enabled() {
        let (base, row) = fit.coefficients();
        tracing::info!(
            "HY4 width fit: rows={rows} ms={ms:.1} -> base={base:.1} row={row:.2} (w={:.0})",
            fit.w
        );
    }
}

/// Expected-tokens-per-millisecond width choice. `survival` is the
/// sequence's decayed per-position conditional acceptance, `max_width` the
/// depth the context slack and configuration permit, and `lanes` the count
/// of sequences sharing the joint verify pass (1 solo): each lane scores
/// the fixed cost share it effectively pays. Falls back to `max_width`
/// when adaptive is off, and honors `ATLAS_HY4_FIXED_WIDTH` pinning.
pub(crate) fn choose_width(survival: &DraftSurvival, max_width: usize, lanes: usize) -> usize {
    let cap = max_width.min(width_cap());
    if cap <= 1 {
        return cap;
    }
    if let Some(w) = fixed_width() {
        return w.min(cap);
    }
    if !adaptive_enabled() {
        return cap;
    }
    let (base, row_ms) = fit().lock().unwrap().coefficients();
    let best = best_width_for_cost(survival, cap, lanes, base, row_ms);
    if log_enabled() {
        tracing::info!(
            "HY4 width: chose {best}/{cap} lanes={lanes:.0} base={base:.1} row_ms={row_ms:.2} \
             expected={:.2}",
            survival.expected(best)
        );
    }
    best
}

fn best_width_for_cost(
    survival: &DraftSurvival,
    cap: usize,
    lanes: usize,
    base: f64,
    row_ms: f64,
) -> usize {
    let lanes = lanes.max(1) as f64;
    let mut best = 1usize;
    let mut best_score = f64::MIN;
    for w in 1..=cap {
        let cost = base / lanes + row_ms * (w + 1) as f64;
        let score = f64::from(survival.expected(w)) / cost;
        if score > best_score {
            best_score = score;
            best = w;
        }
    }
    best
}

#[cfg(test)]
#[path = "hy4_width_tests.rs"]
mod tests;
