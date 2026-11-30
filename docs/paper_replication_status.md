# ICCP 2017 replication status

The original I12 archive is a protocol-level comparison. It reproduces the
paper's simulated probe families, dimensions, trial counts and method roster,
but its solver backends and resource ceilings are documented variants. Its
Tables 1–2 timing numbers cannot support an equal-work speed comparison with
the paper, and PhaseLift, PhaseMax and several binary-amplitude results do not
match the published plots. The existing
`docs/results/iccp2017_benchmark_reproduction.pdf` and companion CSV show the
figure-by-figure evidence. Historical I12 artifacts remain unchanged.

## Measured phase-SLM correction

The paper's 40 × 40 phase calibration uses all 19,200 released patterns,
equivalent to 12 patterns per unknown input mode. I12 used 17,280 for fitting
and 1,920 for validation. The follow-up in
`configs/benchmarks/iccp2017_phase_calibration.json` fits all 19,200 and
reserves only the five released test patterns. It keeps all 1,600 modes.

The prior I12 pilot learned both field-noise and coefficient-prior variances,
which collapsed the mean coefficients toward zero. Two additional training-only
rows (detectors 8304 and 41072) also collapsed under this setting. When the
coefficient prior stayed fixed and only noise was learned, their training
residuals were 0.416 and 0.401. The follow-up therefore uses a single
50-iteration prVBEM pilot at detector 8208 with a fixed initial prior, then
transfers its learned noise and posterior coefficient second moment to prGAMP.
This follows Table 3's noise-only prVBEM setting more closely, but remains an
independent Python implementation and is not exact author-code parity.

The 32-row follow-up finished: 32/32 finite estimates, 0 convergence flags
at the fixed paper budget of 50 updates, training relative amplitude residual
0.391, and test residual 0.519. Eighteen of the 32 fitted rows have training
residual below 0.4. These are selected camera pixels, not the full TM.
The saved estimates and scores were independently replayed by
`scripts/check_i12.py --scope rice`.

## Full-frame and imaging work

`scripts/run_iccp_phase_full.py` fitted the complete 65,536-detector camera in
resumable 32-row tiles. Its batch prGAMP computes independent row updates with
shared matrix products. Numerical tests match the scalar solver on real and
complex probes; a real Rice tile matched its separately fitted detector 8208
to relative coefficient discrepancy 2.5e-15. The tile checker independently
recomputed held-out prediction errors and verified 65,536/65,536 detector
estimates. All rows reached the fixed 50-iteration budget without a convergence
flag. The pooled held-out relative amplitude residual is 0.47724; 36,044
rows pass the 0.4 training-residual threshold. The compact archived result is
`docs/results/iccp2017_phase_full_summary.json`; full tile coefficients remain
in `runs/iccp2017_phase_full`.

The second retrieval stage ran on all five test patterns with the filtered
36,044-row TM and again with all 65,536 rows. It uses Wirtinger Flow and is
labelled as such. The filtered image phase NMSEs are 1.090-1.129 and binary
pattern accuracies are 0.536-0.551; the all-row results are worse. Thus the
present image solver does not reproduce the paper's recognizable images.
Summaries are in `docs/results/iccp2017_phase_images_filtered_summary.json`
and `docs/results/iccp2017_phase_images_all_summary.json`. The paper does not
fully specify its imaging solver settings. The five test patterns were
previously reported by this project, so these are replication checks rather
than a fresh confirmatory test set.

As a calibration reference, a separate read-only prediction from the authors'
released phase `A_prVAMP.mat` scored 0.48474 pooled held-out amplitude
residual, compared with 0.47724 from our prGAMP matrix. The authors' released
phase `A_GS.mat` scored 0.48896. These comparisons use the five released test
frames and do not establish coefficient-level equivalence. They suggest that
the current imaging failure cannot be attributed solely to an unusually high
test-frame prediction residual from our calibrated matrix.

## Measured amplitude-SLM release

The complete Rice `AmpSLM_64x64` release is now available locally. HDF5
inspection confirms 49,152 calibration pairs, six held-out test pairs, 4,096
SLM modes, and 65,536 camera pixels. The release also includes the authors'
fitted `A_GS` and `A_prVAMP` matrices. The release ReadMe mistakenly calls the
64 x 64 folder a 16 x 16 resolution; the matrix shapes and source scripts
confirm 64 x 64. All six test patterns have grayscale values, and none of the
test camera observations are saturated at 255.

`scripts/audit_iccp_amplitude_release.py` independently predicts every
held-out camera amplitude from each released matrix. The pooled relative
amplitude residuals are 0.38245 for GS and 0.35848 for prVAMP. Their median
released training residuals are 0.08046 and 0.07475, respectively; all 65,536
rows pass the source imaging script's 0.4 row threshold. Details are saved in
`docs/results/iccp2017_amplitude_release_audit.json`. This is an evaluation of
the published matrices, not a new calibration fit. The author-supplied
calibration script requires MATLAB, GPU acceleration, and the gampmatlab
toolbox; those are not present in the current workspace.

## Other remaining components

A paired 50-trial diagnostic at the paper's Gaussian 256-mode, 12N setting
isolated the PhaseMax anchor difference. With 50 ADMM updates, the paper-style
random anchor produced median coefficient NMSE 0.939; replacing only the
anchor with a spectral estimate gave 1.55e-6. The detailed trial outcomes are
in `docs/results/phasemax_anchor_study.json`. The spectral arm reproduces the
paper figure's near-baseline behavior but **does not follow Table 3's stated
random start**. It is a labelled sensitivity analysis, not a replacement for
the archived random-anchor result.

- Investigate and replace the unsuccessful phase imaging solver, using the
  authors' released matrix as a control and comparing both before denoising.
- Refit the 64 x 64 amplitude-SLM TM from its 49,152 raw calibration pairs
  with prVAMP and repeat image recovery, or explicitly use the released
  prVAMP matrix as a published-matrix imaging baseline. These are distinct
  claims and should be reported separately.
- Resolve solver-level parity for PhaseLift, PhaseMax and binary-amplitude
  prSAMP/GS cases before claiming numerical reproduction of the paper's
  simulation plots. The exact historical executables and some generator
  settings are not specified in the paper.
- Run uncapped, equal-work timing on a declared machine if a numerical speed
  comparison is desired. Keep shared factorization and pilot costs separate.

Paper: [Metzler et al., ICCP 2017](https://compphotolab.northwestern.edu/wordpress/wp-content/uploads/2017/08/ICCP_paper_uploaded_5_12_17.pdf).
