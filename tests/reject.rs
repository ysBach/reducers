//! Hand-derived behavior tests for `reducers::reject`.

use reducers::reject::{
    self, CcdClipParams, LinearClipParams, MinMaxParams, PclipParams, RejectError, Workspace,
    RESTORED_MAXREJ, RESTORED_NKEEP,
};
use reducers::sigma_clip::{CenFunc, ClipCenter, OutputOptions, Reduction};

const DIAG: OutputOptions = OutputOptions {
    reduction: None,
    diagnostics: true,
};
const MASK_ONLY: OutputOptions = OutputOptions {
    reduction: None,
    diagnostics: false,
};

fn reduce(kind: Reduction) -> OutputOptions {
    OutputOptions {
        reduction: Some(kind),
        diagnostics: false,
    }
}

fn ccd_params(scales: &'static [f64], zeros: &'static [f64]) -> CcdClipParams<'static> {
    CcdClipParams {
        sigma_lower: 3.0,
        sigma_upper: 3.0,
        maxiters: 5,
        nkeep: 1,
        maxrej: usize::MAX,
        revert_on_nkeep: true,
        cenfunc: CenFunc::Median,
        clip_cen: ClipCenter::ClippingCenter,
        rdnoise: 0.0,
        snoise: 0.0,
        gain: 1.0,
        scales,
        zeros,
    }
}

// ---------- hand-derived behavior ----------

#[test]
fn minmax_rejects_ranks_and_breaks_ties_by_input_order() {
    let mut ws = Workspace::new();
    // Two lowest ties (1.0 at indices 0 and 2) and two highest ties (9.0 at 1, 4).
    let x = [1.0_f64, 9.0, 1.0, 5.0, 9.0];
    let p = MinMaxParams {
        q_low: 0.2,
        q_upp: 0.2,
    };
    let r = reject::minmax(&x, None, &p, DIAG, &mut ws).unwrap();
    // Low end rejects the earliest tie; high end rejects the latest tie.
    assert_eq!(r.rejected, &[true, false, false, false, true]);
    assert_eq!(r.retained, 3);
    let d = r.diagnostics.unwrap();
    assert_eq!((d.low, d.upp, d.nit, d.flags), (1.0, 9.0, 1, 0));
    assert!(d.std.is_nan());
    assert!(d.restored_flags.is_empty());
}

#[test]
fn minmax_orders_signed_zeros_and_skips_nonfinite() {
    let mut ws = Workspace::new();
    let x = [0.0_f32, -0.0, f32::NAN, f32::INFINITY, 3.0];
    let p = MinMaxParams {
        q_low: 0.34,
        q_upp: 0.0,
    };
    // Three finite samples: int(3 * 0.34 + 0.001) = 1 low rejection, -0.0 first.
    let r = reject::minmax(
        &x,
        Some(&[false, false, false, false, false]),
        &p,
        DIAG,
        &mut ws,
    )
    .unwrap();
    assert_eq!(r.rejected, &[false, true, true, true, false]);
    assert_eq!(r.retained, 2);
    let d = r.diagnostics.unwrap();
    assert_eq!(d.low.to_bits(), 0.0_f32.to_bits());
    assert_eq!(d.upp, 3.0);
}

#[test]
fn minmax_all_masked_and_overlapping_counts_reject_everything() {
    let mut ws = Workspace::new();
    let x = [1.0_f64, 2.0, 3.0];
    let r = reject::minmax(
        &x,
        Some(&[true, true, true]),
        &MinMaxParams {
            q_low: 0.5,
            q_upp: 0.5,
        },
        OutputOptions {
            reduction: Some(Reduction::Mean),
            diagnostics: true,
        },
        &mut ws,
    )
    .unwrap();
    assert_eq!(r.rejected, &[true; 3]);
    assert_eq!(r.retained, 0);
    assert!(r.value.unwrap().is_nan());
    let d = r.diagnostics.unwrap();
    assert!(d.low.is_nan() && d.upp.is_nan());
    assert_eq!(d.flags, 1);

    let r = reject::minmax(
        &x,
        None,
        &MinMaxParams {
            q_low: 1.0,
            q_upp: 1.0,
        },
        MASK_ONLY,
        &mut ws,
    )
    .unwrap();
    assert_eq!(r.rejected, &[true; 3]);
    assert_eq!(r.retained, 0);
}

#[test]
fn pclip_rejects_tails_and_restores_to_nkeep() {
    let mut ws = Workspace::new();
    let x = [10.0_f64, 11.0, 9.0, 10.0, 100.0, 10.5, -80.0];
    let p = PclipParams {
        offset: reject::pclip_offset(-0.5, x.len()),
        sigma_lower: 3.0,
        sigma_upper: 3.0,
        nkeep: 0,
    };
    assert_eq!(p.offset, -1);
    // Sorted: -80, 9, 10, 10, 10.5, 11, 100; median 10; rank 3 gives sigma 0.
    let r = reject::pclip(&x, None, &p, DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false; 7]);
    // Rank offset -2 gives sigma = 10 - 9 = 1: both outliers are rejected.
    let p = PclipParams { offset: -2, ..p };
    let r = reject::pclip(&x, None, &p, DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false, false, false, false, true, false, true]);
    assert_eq!(r.retained, 5);
    let d = r.diagnostics.unwrap();
    assert_eq!((d.low, d.upp), (9.0, 11.0));
    // Fewer than nkeep + 1 retained samples: nothing is rejected.
    let p = PclipParams { nkeep: 7, ..p };
    assert_eq!(
        reject::pclip(&x, None, &p, MASK_ONLY, &mut ws)
            .unwrap()
            .retained,
        7
    );
}

#[test]
fn pclip_offset_matches_iraf_clamping() {
    assert_eq!(reject::pclip_offset(-0.5, 10), -2);
    assert_eq!(reject::pclip_offset(0.5, 10), 2);
    assert_eq!(reject::pclip_offset(0.0, 10), 1);
    assert_eq!(reject::pclip_offset(-0.01, 10), -1);
    assert_eq!(reject::pclip_offset(-9.0, 10), -5);
    assert_eq!(reject::pclip_offset(9.0, 10), 5);
    assert_eq!(reject::pclip_offset(-0.5, 1), -1);
    assert_eq!(reject::pclip_offset(2.7, 0), 1);
}

#[test]
fn pclip_restores_equal_residuals_together() {
    // Median 2.5 and rank offset -1 give sigma = 2.5 - 1 = 1.5, so thresholds
    // of 0.2 reject all four samples. Restoring one sample for nkeep = 1 also
    // restores the other sample with the same residual, 0.5 / 1.5.
    let mut ws = Workspace::new();
    let x = [4.0_f64, 1.0, 3.0, 2.0];
    let p = PclipParams {
        offset: -1,
        sigma_lower: 0.2,
        sigma_upper: 0.2,
        nkeep: 1,
    };
    let r = reject::pclip(&x, None, &p, MASK_ONLY, &mut ws).unwrap();
    assert_eq!(r.rejected, &[true, true, false, false]);
    assert_eq!(r.retained, 2);
}

#[test]
fn ccdclip_rejects_outlier_with_poisson_noise() {
    let mut ws = Workspace::with_capacity(6);
    // Center 100, gain 1, no read noise: sigma = 10, so 3 sigma = 30.
    let x = [100.0_f64, 95.0, 105.0, 100.0, 160.0, 100.0];
    let r = reject::ccdclip(&x, None, &ccd_params(&[], &[]), DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false, false, false, false, true, false]);
    assert_eq!(r.retained, 5);
    let d = r.diagnostics.unwrap();
    assert_eq!(
        (d.low, d.upp, d.std, d.nit, d.flags),
        (95.0, 105.0, 10.0, 2, 0)
    );
    assert_eq!(d.restored_flags, &[0; 6]);
}

#[test]
fn ccdclip_rollback_marks_restored_samples() {
    let mut ws = Workspace::new();
    let x = [100.0_f64, 100.0, 100.0, 160.0, 40.0];
    let p = CcdClipParams {
        nkeep: 4,
        ..ccd_params(&[], &[])
    };
    let r = reject::ccdclip(&x, None, &p, DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false; 5]);
    assert_eq!(r.retained, 5);
    let d = r.diagnostics.unwrap();
    assert_eq!(d.flags, 4);
    assert_eq!(d.restored_flags, &[0, 0, 0, RESTORED_NKEEP, RESTORED_NKEEP]);

    // maxrej counts initial exclusions: one NaN plus two tentative rejections.
    let x = [100.0_f64, 100.0, f64::NAN, 160.0, 40.0, 100.0];
    let p = CcdClipParams {
        maxrej: 2,
        ..ccd_params(&[], &[])
    };
    let r = reject::ccdclip(&x, None, &p, DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false, false, true, false, false, false]);
    let d = r.diagnostics.unwrap();
    assert_eq!(d.flags, 8);
    assert_eq!(
        d.restored_flags,
        &[0, 0, 0, RESTORED_MAXREJ, RESTORED_MAXREJ, 0]
    );
}

#[test]
fn ccdclip_scaled_noise_uses_input_units() {
    let mut ws = Workspace::new();
    // Normalized center 100 and scale 4 give input signal 400 and input sigma
    // 20, i.e. normalized sigma 5. A residual of 16 (> 3 * 5) is rejected.
    let x = [100.0_f64, 100.0, 116.0, 100.0];
    let p = ccd_params(&[4.0; 4], &[0.0; 4]);
    let r = reject::ccdclip(&x, None, &p, MASK_ONLY, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false, false, true, false]);
    // Unscaled: sigma 10, residual 16 survives.
    let r = reject::ccdclip(&x, None, &ccd_params(&[], &[]), MASK_ONLY, &mut ws).unwrap();
    assert_eq!(r.rejected, &[false; 4]);
}

#[test]
fn linearclip_maxrej_ignores_initial_exclusions_and_mask_includes_them() {
    let mut ws = Workspace::new();
    let x = [10.0_f64, 10.0, 50.0, f64::NAN, 10.0, -30.0];
    let p = LinearClipParams {
        low_scale: 1.0,
        low: 5.0,
        upp_scale: 1.0,
        upp: 5.0,
        maxiters: 3,
        nkeep: 0,
        maxrej: 2,
        cenfunc: CenFunc::Median,
        revert_on_nkeep: false,
    };
    let mask = [true, false, false, false, false, false];
    let r = reject::linearclip(&x, Some(&mask), &p, DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[true, false, true, true, false, true]);
    assert_eq!(r.retained, 2);
    let d = r.diagnostics.unwrap();
    // Iteration 2 rejects nothing, so its thresholds are accepted.
    assert_eq!((d.low, d.upp, d.nit, d.flags), (5.0, 15.0, 2, 1));
    let p = LinearClipParams { maxrej: 1, ..p };
    let r = reject::linearclip(&x, Some(&mask), &p, DIAG, &mut ws).unwrap();
    assert_eq!(r.rejected, &[true, false, false, true, false, false]);
    let d = r.diagnostics.unwrap();
    assert_eq!(d.flags, 1 | 8);
    assert_eq!(
        d.restored_flags,
        &[0, 0, RESTORED_MAXREJ, 0, 0, RESTORED_MAXREJ]
    );
    assert!(d.low.is_nan() && d.upp.is_nan());
}

#[test]
fn reductions_follow_retained_samples() {
    let mut ws = Workspace::new();
    let x = [1.0_f64, 2.0, 3.0, 4.0, 100.0];
    let mm = MinMaxParams {
        q_low: 0.0,
        q_upp: 0.2,
    };
    let mean = reject::minmax(&x, None, &mm, reduce(Reduction::Mean), &mut ws).unwrap();
    assert_eq!(mean.value, Some(2.5));
    let median = reject::minmax(&x, None, &mm, reduce(Reduction::Median), &mut ws).unwrap();
    assert_eq!(median.value, Some(2.5));
    let ccd = reject::ccdclip(
        &[100.0_f32, 160.0, 100.0, 100.0],
        None,
        &ccd_params(&[], &[]),
        reduce(Reduction::Mean),
        &mut ws,
    )
    .unwrap();
    assert_eq!(ccd.value, Some(100.0));
}

#[test]
fn invalid_lengths_are_reported_without_touching_workspace() {
    let mut ws = Workspace::new();
    let x = [1.0_f64, 2.0, 3.0];
    let mm = MinMaxParams {
        q_low: 0.0,
        q_upp: 0.0,
    };
    assert_eq!(
        reject::minmax(&x, Some(&[false]), &mm, MASK_ONLY, &mut ws).unwrap_err(),
        RejectError::MaskLength {
            samples: 3,
            mask: 1
        }
    );
    let p = ccd_params(&[1.0, 1.0, 1.0], &[]);
    assert_eq!(
        reject::ccdclip(&x, None, &p, MASK_ONLY, &mut ws).unwrap_err(),
        RejectError::ScaleLength {
            samples: 3,
            scales: 3,
            zeros: 0
        }
    );
    assert!(!RejectError::ScaleLength {
        samples: 3,
        scales: 3,
        zeros: 0
    }
    .to_string()
    .is_empty());
}

#[test]
fn empty_input_is_valid() {
    let mut ws = Workspace::new();
    let x: [f64; 0] = [];
    let opts = OutputOptions {
        reduction: Some(Reduction::Median),
        diagnostics: true,
    };
    let r = reject::ccdclip(&x, None, &ccd_params(&[], &[]), opts, &mut ws).unwrap();
    assert!(r.rejected.is_empty() && r.retained == 0 && r.value.unwrap().is_nan());
    let mm = MinMaxParams {
        q_low: 0.5,
        q_upp: 0.5,
    };
    assert_eq!(
        reject::minmax(&x, None, &mm, opts, &mut ws)
            .unwrap()
            .retained,
        0
    );
}
