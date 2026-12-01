# Reproduction failure analysis

Reviewed December 1, 2026 against the current Python implementation, the supplied ICCP 2017 paper, the November 2017 Rice MATLAB release, and archived local results.

## Findings

The experiment has several distinct failure mechanisms. The measured image stage uses a different inverse solver from the released demonstration. Its WF update is sensitive to the scale of the calibrated matrix. The original measured Bayesian comparison also used a collapsed shared pilot. Separately, phase-only scoring overstates several simulation failures because real probes admit conjugate solutions. PhaseMax has an experimentally demonstrated anchor problem. PhaseLift and expensive prSAMP cases need a solver-budget audit.

The previous verdict understated the conjugation ambiguity and gave too much weight to comparable forward residuals. A finite calibrated matrix and a competitive test prediction residual establish prediction performance. Successful inverse image recovery requires a separate demonstration.

## Algorithm verdicts

Simulation entries below are finite-trial medians. Gaussian values use 256 modes and 12N noiseless probes. Binary entries use 256 modes, 12N probes, and field-noise sigma = 1. The two binary errors are phase-only / phase-and-conjugation aligned NMSE. These are representative checkpoints, not universal pass criteria.

| Method | Gaussian 12N | Signed binary | Amplitude binary | Assessment |
|---|---:|---:|---:|---|
| prGAMP | 2.13e-4 | 0.00136 / 0.00111 | 4.40e69 / 4.40e69 | Good in the intended zero-mean regimes. Divergence on amplitude probes agrees qualitatively with the paper's failure case. Full measured calibration predicts test frames reasonably, but image suitability remains unresolved. |
| prVAMP | 3.79e-21 | 0.000827 / 0.000799 | 0.553 / 0.00668 | Strong Gaussian and signed results. Amplitude median is substantially better after ambiguity correction, with a remaining conjugation-aware upper quartile of 0.311. No independent full measured amplitude fit yet. |
| prSAMP | 5.13e-8 | 0.0306 / 0.000828 | 0.663 / 0.112 | Good Gaussian and signed recovery after ambiguity correction. Amplitude recovery remains degraded. Large image and measured jobs suffer from budget truncation. |
| prVBEM | 6.80e-6 | 0.368 / 0.000911 | 1.026 / 0.317 | Useful Gaussian and signed results, with variability. Amplitude recovery remains poor. The original measured prior-learning configuration collapses. |
| GS-50 | 1.39e-6 | 0.0500 / 0.000863 | 1.160 / 0.00436 | Several apparent failures arise from ambiguity. Finite iteration reliability varies across targets and trials. |
| GS-100 | 2.57e-18 | 0.000888 / 0.000801 | 1.726 / 0.00401 | Strong at these random-signal checkpoints. The noiseless amplitude smiley still has median NMSE 2.17, so image performance remains inconsistent. |
| WF-50 | 0.0103 | 0.423 / 0.182 | 0/50 finite | Short-budget recovery is incomplete. Amplitude failure is expected qualitatively from the paper. |
| WF-500 | 1.42e-15 | 0.00156 / 0.00141 | 0/50 finite | Good Gaussian and signed simulation recovery. The measured image pipeline fails. |
| PhaseLift | 0.931 | 0.144 / 0.123 | 1.768 / 1.748 | Fails the local recovery checkpoints even after ambiguity correction. Local proximal iterations differ from the author's numerical backend. |
| PhaseMax | 0.939 | 0.939 / 0.880 | 1.185 / 1.142 | Fails these configurations. A paired anchor ablation identifies a major cause in the Gaussian case. |

Large real-probe quartiles must also be interpreted with conjugation awareness. For example, signed prGAMP's phase-only upper quartile is 1.835 while the conjugation-aware upper quartile is 0.00125. A large phase-only quartile alone would incorrectly suggest frequent failure there.

## 1. Measured image solver mismatch

`src/tmbench/imaging.py`, lines 24–26, always constructs WF, runs 50 spectral power iterations, then 500 original-policy updates. The released `Functions/ImagingDemo_prVAMP.m`, lines 40–63 and 93–123, filters detector rows, computes an economy SVD and pseudoinverse, runs GS for 200 iterations, and initializes prVAMP with that estimate. Its prVAMP settings include 200 iterations, tolerance 1e-6, separate message and precision damping, and noise variances estimated from GS residuals. It retries with increased noise on exceptions.

This is a confirmed workflow difference. The paper's Table 3 describes the benchmark algorithms, while the later November release provides a concrete imaging workflow with additional choices. That release is a reference implementation rather than proof of the exact executable used for every published figure.

The paper's Figure 13 already shows recognizable images before BM3D. Missing denoising therefore cannot explain the complete loss of image structure in our raw reconstruction.

## 2. WF scale sensitivity and a controlled diagnostic

`src/tmbench/solvers/wf.py` scales its spectral initializer with the matrix energy, but its update at lines 116–132 uses mu divided by initial coefficient energy. It does not normalize the measured operator or compensate the step for operator scaling. For A' = A/sqrt(c) and I' = I/c, the initializer stays unchanged, while the intensity-loss gradient is multiplied by 1/c squared. Thus equivalent measurement units can yield very different trajectories under the fixed original schedule.

`scripts/diagnose_phase_imaging_scale.py` repeated the first phase test on the same 36,044 selected rows, with the same initializer and 500 iterations. The mean squared matrix entry was 0.00686687, giving a gradient multiplier of 21,207 under unit-entry-power normalization.

| Diagnostic | Measurement residual | Image NMSE | Sign accuracy | Result |
|---|---:|---:|---:|---|
| Original raw WF | 1.00562 | 1.08990 | 54.875% | Reproduces the archived failure |
| Normalized original WF | unavailable | unavailable | unavailable | Nonfinite gradient at iteration 6 |
| Normalized adaptive WF | 0.34627 | 1.55220 | 74.0% | Better data fit, unsuccessful image recovery |

The raw run reduced intensity loss by about 99.1%, so it was making progress. Describing it as completely stalled would be incorrect. The adaptive normalized run reaches a lower measured residual while its coefficient NMSE gets worse. Its accuracy remains below the smiley's 77.25% majority-sign reference. This one-frame diagnostic supports scale-sensitive optimization as a contributor, while leaving initialization, matrix structure, model mismatch and inverse ambiguity unresolved. It is insufficient to select a replacement solver for the full test set.

## 3. Conjugation ambiguity inflates simulation errors

For real X, |X x| = |X conjugate(x)|. Global phase alignment alone can penalize a valid conjugate solution. `src/tmbench/solvers/prvamp/utils.py` supports both scores, and `scripts/run_i12.py` already saves the second metric for real-probe simulations. The paper's section 2.2.4 specifies global phase alignment, without resolving this issue explicitly. Both scores should be reported, with the paper-style score retained for direct comparison.

The strongest example is GS-100 with amplitude probes, whose median changes from 1.726 to 0.00401. Its corrected upper quartile is 0.00498. The same correction reveals strong signed-probe prSAMP and prVBEM performance. It does not rescue amplitude prGAMP, PhaseLift or PhaseMax.

Real calibration probes also permit a conjugation ambiguity independently for each fitted detector row. Each such row remains valid on real input patterns, but a complex-valued image solver can explore a different feasible space. This is a structural consideration to test with a real-input model, not an established explanation for the measured image failure.

## 4. The original shared Bayesian pilot failed

`scripts/run_i12.py` originally learned both prior and noise variance. The pilot coefficient norm collapsed to approximately 1.19e-36 and its training residual reached 1.0. Passing those parameters into prGAMP, prVAMP and prSAMP invalidates a simple ranking of those algorithms from that measured run. Standalone measured prVBEM also learns both variances through `src/tmbench/benchmark.py`.

The follow-up held the initial prior fixed, learned noise, and transferred the posterior coefficient second moment. On the same 32-row selection, the prGAMP pooled test residual improved from approximately 1.0 to 0.519. The full fit achieved 0.477 on a larger population. Multiple settings changed together, so the observed improvement cannot be assigned solely to one update. Separate training-row diagnostics also support a role for prior-learning collapse.

The corrected shared pilot was rerun for prGAMP only. Measured prVAMP and prSAMP remain unevaluated under that corrected policy.

## 5. PhaseMax anchor choice is experimentally causal

`src/tmbench/benchmark.py`, lines 117–120, supplies a random anchor for simulations and a spectral anchor for measured fits. The anchor defines the PhaseMax objective. In the archived 50-pair Gaussian ablation, changing only that anchor moved median NMSE from 0.939243 to 1.55349e-6, with 50 ADMM updates in both arms. This is direct evidence of the anchor's effect in that regime.

The paper lists a random initialization for PhaseMax. Its precise relationship to the historical objective anchor and backend needs verification. A spectral-anchor variant improves our implementation but changes the stated initialization protocol. The result should be labelled accordingly.

## 6. Iteration counts and time limits change the experiments

The local PhaseLift backend is an accelerated proximal method for a trace-penalized intensity objective with a conservative Lipschitz-bound step. The PhaseMax backend uses ADMM. Fifty iterations of these backends do not imply the same optimization effort as fifty iterations of another package. The 1,024-mode PhaseLift run stops under a 20 CPU-second safeguard, whereas the paper reports 12,321 seconds. Its incomplete result cannot establish algorithmic failure or a speedup under matched accuracy.

prSAMP's per-detector VBEM warm start is charged inside the time budget. In the 8-second measured comparison, every prSAMP fit ends before a usable swept estimate is returned. Noise-sweep failures at 256 modes still require an algorithm/settings explanation because those records reach the iteration limit. Increasing the time budget alone cannot explain every prSAMP discrepancy.

The release's `ConstructTM_prVAMP.m` adds GS initialization, rejection of high-residual calibration patterns, 200 iterations, separate precision damping, per-row variance initialization, noise retries, and retention of a GS row unless prVAMP improves its training residual. The local scalar-variance implementation uses another damping schedule and a dense Gaussian prior. These are confirmed differences whose individual effects remain unmeasured.

## Recommended repair sequence

1. Add conjugation-aware simulation results and finite coverage to the main comparison tables. Correct algorithm verdicts without discarding the paper-style scores.
2. Establish the released GS-to-prVAMP imaging workflow on the released phase matrix as a control, then run the same workflow on our matrix. This isolates whether the calibrated matrix adds a performance gap under a functioning inverse solver.
3. Keep WF as an explicit variant, correct its treatment of scaling and record initial/final objective and gradient diagnostics. Verify recovery on simulated measurements formed from the released matrix before interpreting measured images.
4. Repeat the measured prVBEM/prVAMP/prSAMP comparisons with a training-validated pilot and sufficient warm-start time. Treat prior-learning collapse as a configuration failure.
5. Validate PhaseMax with a declared anchor policy and PhaseLift with convergence and accuracy criteria. Run timing comparisons only after the numerical tasks match.
6. Perform independent amplitude calibration and image reconstruction. Current amplitude audit scores describe released matrices.

The production solver code was inspected without modification in this analysis. The new WF ablation uses a separate output directory. Evidence is in `docs/results/i12_summary.json`, `docs/results/phasemax_anchor_study.json`, and `docs/results/iccp2017_imaging_scale_diagnostic.json`.
