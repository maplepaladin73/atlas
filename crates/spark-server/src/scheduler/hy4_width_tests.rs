// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

#[test]
fn seeded_fit_recovers_prior() {
    let fit = CostFit::seeded();
    let (base, row) = fit.coefficients();
    assert!((base - PRIOR_BASE_MS).abs() < 1.0, "base {base}");
    assert!((row - PRIOR_ROW_MS).abs() < 0.2, "row {row}");
}

#[test]
fn fit_tracks_live_samples() {
    let mut fit = CostFit::seeded();
    // Live distribution far from the prior: 40 ms fixed + 8 ms/row.
    for rows in [2, 4, 6, 8] {
        for _ in 0..200 {
            fit.add(rows as f64, 40.0 + 8.0 * rows as f64);
        }
    }
    let (base, row) = fit.coefficients();
    assert!((base - 40.0).abs() < 6.0, "base {base}");
    assert!((row - 8.0).abs() < 1.0, "row {row}");
}

#[test]
fn degenerate_fit_falls_back_to_prior() {
    let fit = CostFit {
        w: 1.0,
        sx: 3.0,
        sxx: 9.0,
        sy: 90.0,
        sxy: 270.0,
    };
    let (base, row) = fit.coefficients();
    assert_eq!((base, row), (PRIOR_BASE_MS, PRIOR_ROW_MS));
}

#[test]
fn predictable_text_widens_unpredictable_narrows() {
    // Survival curves are content-independent here: what matters is that
    // the chooser is monotone in acceptance. High conditional acceptance
    // (hot burst) must not pick a narrower width than low acceptance.
    let mut hot = DraftSurvival::default();
    for _ in 0..40 {
        hot.record(7, 7);
    }
    let mut cold = DraftSurvival::default();
    for _ in 0..40 {
        cold.record(7, 0);
    }
    let wide = choose_width(&hot, 7, 1);
    let narrow = choose_width(&cold, 7, 1);
    assert!(wide >= narrow, "wide {wide} narrow {narrow}");
    assert!((1..=7).contains(&wide) && (1..=7).contains(&narrow));
}

#[test]
fn width_respects_cap_and_lanes() {
    let mut survival = DraftSurvival::default();
    for _ in 0..40 {
        survival.record(7, 7);
    }
    assert!(choose_width(&survival, 2, 1) <= 2);
    assert!(choose_width(&survival, 0, 1) == 0);
    // Sharing the fixed cost across lanes never narrows the choice.
    assert!(choose_width(&survival, 7, 4) >= choose_width(&survival, 7, 1) - 1);
}

#[test]
fn measured_cost_prior_narrows_low_survival_prose_to_width_two() {
    let mut survival = DraftSurvival::default();
    for _ in 0..10 {
        for accepted in [0, 1, 0, 1, 0, 2] {
            survival.record(5, accepted);
        }
    }
    assert_eq!(
        best_width_for_cost(&survival, 5, 1, PRIOR_BASE_MS, PRIOR_ROW_MS),
        2
    );
}
