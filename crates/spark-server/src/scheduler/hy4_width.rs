// SPDX-License-Identifier: AGPL-3.0-only

//! Adaptive DFly draft depth for the HY4 ngram lane
//! (`ATLAS_HY4_ADAPTIVE_WIDTH`, default ON; `=0` pins `--num-drafts`).
//!
//! A speculative step pays two costs: the target verify (whose cost grows
//! with verified rows) and the DFly proposal (whose correction loop grows
//! with draft depth). Serial decode is therefore width 0 in the same
//! expected-tokens-per-millisecond comparison: low-survival prose should
//! fall back to plain decode instead of paying even the narrowest verify,
//! while predictable text should remain wide. Each sequence already keeps a
//! decayed per-position conditional-acceptance estimator
//! (`dflash_width::DraftSurvival`, shared with the GLM lane); this module
//! prices those actions and picks the maximum-scoring width.
//!
//! The verify cost model is measured online: a decayed least-squares fit of
//! verify-step milliseconds over verify rows, fed by the scheduler's own
//! per-step timing (`verify_us`), seeded with a prior of 55 ms +
//! 7.4 ms/row measured on the production TP2 pair (2026-12-01 prose width
//! sweep). Solo steps fit the whole pass; batched steps fit the joint pass
//! once (total rows), and each lane's width is then scored against its cost
//! share — the fixed part divided across the lanes sharing the pass.
//!
//! The proposal cost model is likewise a decayed least-squares fit, but over
//! draft count. It is seeded from the 2026-12-01 width-5 production timing
//! breakdown (18.17 ms total: trunk 7.24, correction non-head 2.34, head
//! 8.54). The split into fixed and per-draft cost is provisional until the
//! fixed-width timing sweep measures widths 1–5; override it with
//! `ATLAS_HY4_PROPOSE_PRIOR=base_ms,draft_ms`. Only solo proposal timings
//! train the fit. Multi-lane proposals are logged but not fitted yet because
//! their trunk/head costs amortize differently across lanes.
//!
//! Width 0 uses `ATLAS_HY4_SERIAL_MS` (default 58.5 ms, the measured
//! 2026-12-01 TP2 serial prose step) as the serial action cost. Because a
//! width-0 sequence cannot observe acceptance while it is serial, the
//! controller periodically spends one speculative probe step and then
//! re-prices the action. `ATLAS_HY4_WIDTH_ZERO=0` disables width 0,
//! `ATLAS_HY4_WIDTH_PROBE_SERIAL=n` sets the serial-step probe interval
//! (default 64), and `ATLAS_HY4_WIDTH_ZERO_MARGIN=x` requires serial to be
//! `x` times as efficient before width 0 wins (default 1.0).
//!
//! `ATLAS_HY4_FIXED_WIDTH=w` pins a nonzero width instead (cost sweeps), and
//! `ATLAS_HY4_WIDTH_LOG=1` traces the fits and each width decision.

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

fn width_zero_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_HY4_WIDTH_ZERO").ok().as_deref() != Some("0"))
}

fn probe_interval() -> u32 {
    static INTERVAL: OnceLock<u32> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("ATLAS_HY4_WIDTH_PROBE_SERIAL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(64)
    })
}

fn width_zero_margin() -> f64 {
    static MARGIN: OnceLock<f64> = OnceLock::new();
    *MARGIN.get_or_init(|| {
        std::env::var("ATLAS_HY4_WIDTH_ZERO_MARGIN")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    })
}

fn serial_ms() -> f64 {
    static MS: OnceLock<f64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ATLAS_HY4_SERIAL_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(SERIAL_PRIOR_MS)
    })
}

fn propose_prior() -> (f64, f64) {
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

fn log_enabled() -> bool {
    static LOG: OnceLock<bool> = OnceLock::new();
    *LOG.get_or_init(|| std::env::var("ATLAS_HY4_WIDTH_LOG").ok().as_deref() == Some("1"))
}

/// Decayed least-squares fit of milliseconds over a one-dimensional width or
/// row count. The prior is implanted as weighted synthetic samples so the
/// fit has a sane two-parameter shape before live widths diversify.
struct CostFit {
    prior_base_ms: f64,
    prior_row_ms: f64,
    w: f64,
    sx: f64,
    sxx: f64,
    sy: f64,
    sxy: f64,
}

const DECAY: f64 = 0.98;
const VERIFY_PRIOR_BASE_MS: f64 = 55.0;
const VERIFY_PRIOR_ROW_MS: f64 = 7.4;
/// Provisional linearization of the width-5 propose timing. The correction
/// loop unquestionably scales with draft count; how much of the trunk is
/// fixed versus row-scaling is what the width sweep is meant to measure.
const PROPOSE_PRIOR_BASE_MS: f64 = 5.4;
const PROPOSE_PRIOR_DRAFT_MS: f64 = 2.55;
/// 17.09 tok/s serial prose control measured on the production TP2 pair,
/// 2026-12-01 (`disable_mtp=true`, zero verify rows): 1000/17.09 ≈ 58.5 ms.
const SERIAL_PRIOR_MS: f64 = 58.5;

impl CostFit {
    fn seeded(prior_base_ms: f64, prior_row_ms: f64) -> Self {
        let mut fit = Self {
            prior_base_ms,
            prior_row_ms,
            w: 0.0,
            sx: 0.0,
            sxx: 0.0,
            sy: 0.0,
            sxy: 0.0,
        };
        for rows in 1..=8 {
            fit.add(rows as f64, prior_base_ms + prior_row_ms * rows as f64);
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

    /// Fitted `(fixed_ms, per_unit_ms)`, clamped to physically sane bounds.
    fn coefficients(&self) -> (f64, f64) {
        let denom = self.sxx - self.sx * self.sx / self.w;
        if denom <= 1e-9 {
            return (self.prior_base_ms, self.prior_row_ms);
        }
        let slope = (self.sxy - self.sx * self.sy / self.w) / denom;
        let intercept = (self.sy - slope * self.sx) / self.w;
        (intercept.clamp(1.0, 500.0), slope.clamp(0.05, 30.0))
    }
}

fn verify_fit() -> &'static Mutex<CostFit> {
    static FIT: OnceLock<Mutex<CostFit>> = OnceLock::new();
    FIT.get_or_init(|| Mutex::new(CostFit::seeded(VERIFY_PRIOR_BASE_MS, VERIFY_PRIOR_ROW_MS)))
}

fn propose_fit() -> &'static Mutex<CostFit> {
    static FIT: OnceLock<Mutex<CostFit>> = OnceLock::new();
    FIT.get_or_init(|| {
        let (base, draft) = propose_prior();
        Mutex::new(CostFit::seeded(base, draft))
    })
}

/// Record one measured verify step: `rows` verified rows costing `ms`.
/// Batched verifies are recorded once with their total rows; solo verifies
/// with their width. Rows past the width cap still price the fit — the
/// regression only needs (rows, cost) pairs, not speculation geometry.
pub(crate) fn record_verify_cost(rows: usize, ms: f64) {
    if rows == 0 || !ms.is_finite() || ms <= 0.0 {
        return;
    }
    let mut fit = verify_fit().lock().unwrap();
    fit.add(rows as f64, ms);
    if log_enabled() {
        let (base, row) = fit.coefficients();
        tracing::info!(
            "HY4 width fit: rows={rows} ms={ms:.1} -> base={base:.1} row={row:.2} (w={:.0})",
            fit.w
        );
    }
}

/// Record one measured DFly proposal. Solo proposals train the online fit;
/// multi-lane joint proposals are only logged because their fixed head/trunk
/// cost is shared across lanes and is not yet separable in this fit.
pub(crate) fn record_propose_cost(width: usize, lanes: usize, ms: f64) {
    if width == 0 || lanes == 0 || !ms.is_finite() || ms <= 0.0 {
        return;
    }
    if lanes == 1 {
        let mut fit = propose_fit().lock().unwrap();
        fit.add(width as f64, ms);
        if log_enabled() {
            let (base, draft) = fit.coefficients();
            tracing::info!(
                "HY4 propose fit: width={width} lanes={lanes} ms={ms:.1} -> base={base:.1} draft={draft:.2} (w={:.0})",
                fit.w
            );
        }
    } else if log_enabled() {
        tracing::info!(
            "HY4 propose cost: width={width} lanes={lanes} ms={ms:.1} (joint, not fitted)"
        );
    }
}

/// Per-sequence width-0/probe state. Unlike `DraftSurvival`, this is HY4
/// policy state rather than an acceptance statistic.
#[derive(Default, Debug)]
pub(crate) struct WidthState {
    serial_steps: u32,
}

fn nonzero_width_for_cost(
    survival: &DraftSurvival,
    cap: usize,
    lanes: usize,
    verify_base: f64,
    verify_row_ms: f64,
    propose_base: f64,
    propose_draft_ms: f64,
) -> (usize, f64) {
    let lanes = lanes.max(1) as f64;
    let mut best = 1usize;
    let mut best_score = f64::MIN;
    for w in 1..=cap {
        let verify_cost = verify_base / lanes + verify_row_ms * (w + 1) as f64;
        // The joint proposer amortizes its fixed trunk pass across lanes.
        // Keeping the per-draft term per lane is conservative until the
        // multi-lane correction-head sharing is measured and fitted.
        let propose_cost = propose_base / lanes + propose_draft_ms * w as f64;
        let score = f64::from(survival.expected(w)) / (verify_cost + propose_cost);
        if score > best_score {
            best_score = score;
            best = w;
        }
    }
    (best, best_score)
}

fn economic_width_for_cost(
    survival: &DraftSurvival,
    cap: usize,
    lanes: usize,
    verify_base: f64,
    verify_row_ms: f64,
    propose_base: f64,
    propose_draft_ms: f64,
    serial_ms: f64,
    zero_margin: f64,
) -> (usize, usize, f64, f64) {
    let (best, best_score) = nonzero_width_for_cost(
        survival,
        cap,
        lanes,
        verify_base,
        verify_row_ms,
        propose_base,
        propose_draft_ms,
    );
    let serial_score = 1.0 / serial_ms;
    let economic = if serial_score * zero_margin >= best_score {
        0
    } else {
        best
    };
    (economic, best, best_score, serial_score)
}

/// One immutable width decision before probe state is applied. Keeping the
/// scoring step pure lets the batched planner reprice speculative lanes as
/// width-0 lanes drop out of the joint pass without mutating probe state.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WidthChoice {
    economic: usize,
    best_nonzero: usize,
    best_score: f64,
    serial_score: f64,
    verify_base: f64,
    verify_row_ms: f64,
    propose_base: f64,
    propose_draft_ms: f64,
    serial_ms: f64,
    expected: f32,
    cap: usize,
    lanes: usize,
    probeable: bool,
}

impl WidthChoice {
    pub(crate) fn terminal(width: usize, cap: usize, lanes: usize) -> Self {
        Self {
            economic: width,
            best_nonzero: width,
            best_score: 0.0,
            serial_score: 0.0,
            verify_base: 0.0,
            verify_row_ms: 0.0,
            propose_base: 0.0,
            propose_draft_ms: 0.0,
            serial_ms: 0.0,
            expected: 0.0,
            cap,
            lanes,
            probeable: false,
        }
    }

    pub(crate) fn economic(&self) -> usize {
        self.economic
    }
}

/// Score width 0..=cap without mutating probe state. Fixed-width and
/// adaptive-off configurations are terminal choices; only the adaptive cost
/// policy is probeable.
pub(crate) fn plan_width(survival: &DraftSurvival, max_width: usize, lanes: usize) -> WidthChoice {
    let cap = max_width.min(width_cap());
    if cap == 0 {
        return WidthChoice::terminal(0, cap, lanes);
    }
    if let Some(w) = fixed_width() {
        return WidthChoice::terminal(w.min(cap), cap, lanes);
    }
    if !adaptive_enabled() {
        return WidthChoice::terminal(cap, cap, lanes);
    }
    let (verify_base, verify_row_ms) = verify_fit().lock().unwrap().coefficients();
    let (propose_base, propose_draft_ms) = propose_fit().lock().unwrap().coefficients();
    let serial = serial_ms();
    let margin = width_zero_margin();
    let (mut economic, best_nonzero, best_score, serial_score) = economic_width_for_cost(
        survival,
        cap,
        lanes,
        verify_base,
        verify_row_ms,
        propose_base,
        propose_draft_ms,
        serial,
        margin,
    );
    if !width_zero_enabled() {
        economic = best_nonzero;
    }
    WidthChoice {
        economic,
        best_nonzero,
        best_score,
        serial_score,
        verify_base,
        verify_row_ms,
        propose_base,
        propose_draft_ms,
        serial_ms: serial,
        expected: survival.expected(best_nonzero),
        cap,
        lanes,
        probeable: true,
    }
}

fn apply_probe(
    economic: usize,
    best_nonzero: usize,
    state: &mut WidthState,
    interval: u32,
) -> (usize, bool) {
    if economic != 0 {
        state.serial_steps = 0;
        return (economic, false);
    }
    if state.serial_steps >= interval {
        state.serial_steps = 0;
        return (best_nonzero, true);
    }
    state.serial_steps = state.serial_steps.saturating_add(1);
    (0, false)
}

/// Apply probe state to an immutable width choice. This is the single
/// mutation point, so multi-lane fixed-point replanning cannot consume probe
/// budget merely by evaluating alternatives.
pub(crate) fn finish_width_choice(choice: WidthChoice, state: &mut WidthState) -> usize {
    let (best, probe) = if choice.probeable {
        apply_probe(
            choice.economic,
            choice.best_nonzero,
            state,
            probe_interval(),
        )
    } else {
        (choice.economic, false)
    };
    if log_enabled() {
        tracing::info!(
            "HY4 width: chose {best}/{} lanes={:.0} base={:.1} row_ms={:.2} \
             expected={:.2} propose_base={:.1} propose_draft_ms={:.2} \
             serial_ms={:.1} spec_score={:.5} serial_score={:.5} probe={probe}",
            choice.cap,
            choice.lanes,
            choice.verify_base,
            choice.verify_row_ms,
            choice.expected,
            choice.propose_base,
            choice.propose_draft_ms,
            choice.serial_ms,
            choice.best_score,
            choice.serial_score,
        );
    }
    best
}

/// Expected-tokens-per-millisecond width choice. Width 0 is serial decode;
/// widths 1..=cap are speculative. `survival` is the sequence's decayed
/// per-position conditional acceptance, `state` its probe state, `max_width`
/// the depth the context slack and configuration permit, and `lanes` the
/// count of sequences sharing the joint pass (1 solo): each lane scores the
/// fixed verify/propose cost share it effectively pays. Falls back to
/// `max_width` when adaptive is off, and honors `ATLAS_HY4_FIXED_WIDTH`
/// pinning.
pub(crate) fn choose_width(
    survival: &DraftSurvival,
    state: &mut WidthState,
    max_width: usize,
    lanes: usize,
) -> usize {
    finish_width_choice(plan_width(survival, max_width, lanes), state)
}

#[cfg(test)]
#[path = "hy4_width_tests.rs"]
mod tests;
