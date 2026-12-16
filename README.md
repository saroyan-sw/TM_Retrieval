# TM Retrieval

Public-data transmission-matrix calibration benchmark using verified Rice
PhaseSLM_40x40 pairs, with prVAMP, prGAMP, prVBEM, warm-started prSAMP and
Gerchberg–Saxton, Wirtinger Flow, bounded PhaseLift and bounded PhaseMax adapters.
I01–I10 implementation checkpoints are complete. The public runs
retain nonconvergence and failed calibration outcomes explicitly.

## Setup and inspect
Python 3.10+:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,hdf5]"
.\.venv\Scripts\python.exe -m tmbench inspect-data
.\.venv\Scripts\python.exe -m pytest -q
```

Place the four calibration MAT files in data/raw/phase_slm_40x40. Exact public download URLs and SHA256 hashes are in data/manifests/rice_phase_slm_40x40.json. The raw files are ignored by Git.

Inspection verifies hashes, decodes signed fields, loads the predetermined 32 detectors, checks pairing and frozen splits, and writes runs/rice_phase_slm_40x40/inspection.json. All 1600 input modes are preserved; measurements remain in released intensity counts.

See [dataset inventory](docs/dataset_inventory.md) for acquisition limitations and [handoff](docs/handoff.md) for checkpoint status.

## Lab acquisition (Meadowlark SLM + Alkeria camera)

`tmbench.acquisition` captures calibration probes on the local phase-SLM
setup and stores raw camera frames for later readout and fitting:

```powershell
.\.venv\Scripts\python.exe -m tmbench acquire-check --level 0
.\.venv\Scripts\python.exe -m tmbench acquire --output runs/lab_random_phase_64_001
```

Add `--simulate` to run without hardware. Vendor DLLs stay local (see
[vendor/README.md](vendor/README.md)). See
[lab acquisition](docs/lab_acquisition.md) for the setup chain, output format,
readout presets and differences from the legacy code.

## Benchmark the lab capture

Open the [lab benchmark notebook](notebooks/lab_model_benchmark.ipynb) to explore
the measured model results or launch a new run. It shows the commanded SLM
phases, camera readings, predictions, and errors for individual probes and
detectors. The default run uses `data/lab_random_phase_64_002.zip` and stores
its checkpoints, estimates, and summary in `runs/lab_model_benchmark/`.

## Fit prVAMP on the fixed public subset

```powershell
.\.venv\Scripts\python.exe -m tmbench fit-prvamp --config configs/public/prvamp_i02_damped.json --output runs/prvamp_i02_repeat
```

This uses only training measurements, one common SVD, and the settings in
configs/public/prvamp_i02_damped.json. Each detector writes an estimate, iteration
history and status into the selected output folder. Existing outputs are protected; use
--output with a fresh directory for a new run. See
[source audit](docs/prvamp_source_audit.md) for assumptions and variance conventions.

I01 and I02 checkpoints are complete. Both real-data configurations and all
32 attempted rows are recorded in [results](docs/results/i02_summary.json).
The stronger-damping run produced finite estimates for every row, but all
reached the 300-iteration limit.

## Reproducible fitting and held-out evaluation

```powershell
$env:OPENBLAS_NUM_THREADS='4'
.\.venv\Scripts\python.exe -m tmbench.runner run --output runs/my_prvamp
.\.venv\Scripts\python.exe -m tmbench.runner report --output runs/my_prvamp
.\.venv\Scripts\python.exe scripts/archive_run.py runs/my_prvamp
```

The run command loads, checks and preprocesses the frozen data, fits training
rows, and evaluates validation/test amplitudes. The report command reloads saved
estimates without fitting. The archive command checks byte-identical report
regeneration and recomputes training residuals, then preserves a compact matrix
and provenance/report summary under docs/results. Full row histories remain in
the run directory. Failed rows remain in the attempted-row denominator. Finite
estimates at the iteration limit are not labelled converged.

## Bayesian baselines

```powershell
.\.venv\Scripts\python.exe -m tmbench.runner run --method prgamp --output runs/my_prgamp
.\.venv\Scripts\python.exe -m tmbench.runner run --method prvbem --output runs/my_prvbem
.\.venv\Scripts\python.exe -m tmbench.runner run --method prsamp --output runs/my_prsamp
```

Defaults are versioned in configs/public; prSAMP uses
prsamp_i06_fixed_variance.json. Override with --config.
All commands use the same frozen train/validation/test
split and detector selection. prVBEM estimates variances from training data.
prVBEM defaults run four predetermined training pilots. The initial learned
variances collapsed on this camera subset; that failed calibration is retained.
prSAMP now defaults to an explicit fixed-variance configuration using training
energy, and saves each prVBEM warm start before sweeping. The original pilot
configuration remains available with --config configs/public/prsamp_i06.json.
Timings include all initialization costs. prSAMP's
five-sweep default is a bounded integration check, not a convergence guarantee.

See the [Bayesian source audit](docs/bayes_source_audit.md) for equations, complex
variance conventions, supported probes, safeguards and deviations from reference
implementations. The [handoff](docs/handoff.md) records the integration runs
and the separate I11 and I12 checkpoints.

Completed public integration runs (all keep the full 32-row denominator):

| Checkpoint / method | Finite rows | Converged rows | Validation relative residual | Test relative residual |
|---|---:|---:|---:|---:|
| I03 prVAMP | 32 | 0 | 0.586235 | 0.575469 |
| I04 prGAMP | 32 | 0 | 0.632898 | 0.655574 |
| I05 prVBEM, learned variances | 32 | 0 | 1.000000 | 1.000000 |
| I06 prSAMP, fixed-variance VBEM warm start | 32 | 0 | 0.557684 | 0.480495 |

These use different declared iteration budgets and are not an algorithm ranking.
The prVBEM result is a near-zero-mean failure, despite being finite. Every
completed report was regenerated byte-for-byte from saved estimates. The earlier
interrupted prSAMP pilot trial is preserved separately with 5/32 finite coverage.

## Gerchberg–Saxton baseline

```powershell
$env:OPENBLAS_NUM_THREADS='4'
.\.venv\Scripts\python.exe -m tmbench.runner run --method gs --output runs/my_gs50
.\.venv\Scripts\python.exe -m tmbench.runner run --method gs --config configs/public/gs_i07_100.json --output runs/my_gs100
```

GS uses one cached training-probe pseudoinverse per run and the same seeded
random initialization for both budgets. The default is 50 full projection
cycles. The 100-cycle preset uses the same training and held-out data.
See the [GS source audit](docs/gs_source_audit.md) for the projection equations,
initialization, and singular-value cutoff.

| GS cycles | Finite rows | Validation relative residual | Test relative residual |
|---|---:|---:|---:|
| [50](docs/results/i07_gs50_summary.json) | 32/32 | 0.560646 | 0.520022 |
| [100](docs/results/i07_gs100_summary.json) | 32/32 | 0.559506 | 0.522309 |

All rows reached the preset iteration limit. Each report replayed byte-for-byte
from saved estimates.

## Wirtinger Flow baseline

```powershell
$env:OPENBLAS_NUM_THREADS='4'
.\.venv\Scripts\python.exe -m tmbench.runner run --method wf --output runs/my_wf_original
.\.venv\Scripts\python.exe -m tmbench.runner run --method wf --config configs/public/wf_i08_adaptive.json --output runs/my_wf_adaptive
```

Both presets fit the released training intensities and use the same seeded
spectral initializer. The default policy follows the original learning-rate
ramp. The adaptive policy uses Armijo backtracking. Both allow 50 gradient
updates. See the [WF source audit](docs/wf_source_audit.md) for the gradient,
initialization and step rules.

| WF policy | Finite rows | Validation relative residual | Test relative residual |
|---|---:|---:|---:|
| [Original](docs/results/i08_wf_original_summary.json) | 32/32 | 0.504957 | 0.484315 |
| [Adaptive](docs/results/i08_wf_adaptive_summary.json) | 32/32 | 0.493093 | 0.482124 |

All rows reached the 50-update limit. Both reports replayed byte-for-byte from
saved estimates.

## PhaseLift and PhaseMax on Rice data

The runner defaults to SciPy implementations for both methods. PhaseLift
uses accelerated proximal gradient on a trace-regularized intensity loss
with implicit measurement products. PhaseMax projects onto the measured
amplitude disks and shares a Cholesky factor of the probe Gram matrix
across detectors. Both presets retain finite estimates at their iteration
or time limits and record stopping criteria and residuals.

```powershell
$env:OPENBLAS_NUM_THREADS='4'
.\.venv\Scripts\python.exe -m tmbench.runner run --method phaselift --output runs/my_phaselift
.\.venv\Scripts\python.exe -m tmbench.runner run --method phasemax --output runs/my_phasemax
```

The original bounded SCS variants are available with
`--config configs/public/phaselift_i09.json` and
`--config configs/public/phasemax_i10.json` and the optional `convex` extra.
Their archived Rice runs recorded size rejections. See the
[PhaseLift audit](docs/phaselift_source_audit.md),
[PhaseMax audit](docs/phasemax_source_audit.md), and
[ICCP benchmark protocol notes](docs/dataset_inventory.md#iccp-2017-benchmark-protocol).

## Solver verification and matched benchmark

[I11 evidence](docs/results/i11_verification.json) records the controlled
checks, independent convex references, and Rice training diagnostic. The
[R05 protocol](docs/dataset_inventory.md#frozen-r05-protocol-for-i12)
specifies the separate paper-style simulation and measured Rice comparisons
and gives the resumable run command.

The [I12 summary](docs/results/i12_summary.json) contains the aggregate
metrics and completion counts. The [I12 figures](docs/results/i12_figures.pdf)
show isolated timing, sampling and noise sweeps, representative image
trials, and measured estimates under both budgets.
[Per-fit records](docs/results/i12_trials.jsonl.gz)
preserve statuses and denominators. The
[measured estimates](docs/results/i12_rice_estimates.npz) store a matrix
per method and budget arm, in the frozen detector order.

## Paper phase-SLM calibration follow-up

The original I12 archive remains an exploratory protocol comparison. A separate
paper-style phase calibration uses all 19,200 released calibration patterns
(12 per input mode) and the five supplied test patterns. Its prVBEM pilot learns
noise while keeping the pilot's coefficient prior fixed; the posterior second
moment supplies the shared coefficient variance for prGAMP. This avoids the
observed collapse caused by learning both variances in the original I12 run.
The pilot policy is an explicit interpretation of the paper's prVBEM defaults,
not a verified match to the authors' executable.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe scripts/run_i12.py rice --config configs/benchmarks/iccp2017_phase_calibration.json --workers 1 --output runs/new_phase_calibration --summary runs/new_phase_calibration_summary.json
.\.venv\Scripts\python.exe scripts/check_i12.py --scope rice --output runs/new_phase_calibration
```

The completed 32-detector follow-up is archived in
`docs/results/iccp2017_phase_calibration_summary.json` and its coefficient
archive. It has 32/32 finite rows and a pooled test relative amplitude
residual of 0.519. No row met the solver convergence criterion in the paper's
fixed 50 iterations.

For a full camera calibration, first initialize `runs/iccp2017_phase_full`
with one tile, then run `scripts/launch_iccp_phase_full.ps1`. Each worker
receives a disjoint detector range and resumes from completed tiles. The
full-frame checker recomputes test errors from saved coefficients. Once at
least 6,400 detector rows have finite estimates, the imaging command can
recover the supplied test patterns from their camera measurements:

```powershell
.\.venv\Scripts\python.exe scripts/check_iccp_phase_full.py --output runs/iccp2017_phase_full --require-complete
.\.venv\Scripts\python.exe scripts/reconstruct_iccp_phase.py --calibration runs/iccp2017_phase_full --max-training-residual 0.4 --output runs/iccp2017_phase_images
```

The second stage uses explicitly labelled Wirtinger Flow image retrieval.
The optional 0.4 training-residual threshold reproduces the paper's
detector-selection rule at the imaging stage; calibration coverage always
retains every attempted row.
The paper does not identify all imaging-stage solver settings, so its results
must be compared as a separate implementation variant. The complete phase
run passed verification with 65,536/65,536 finite detector estimates and a
pooled held-out amplitude residual of 0.477. The present Wirtinger Flow image
stage failed to recover the five patterns: filtered binary accuracies were
0.536-0.551. See [replication status](docs/paper_replication_status.md) and
the archived full-frame and image summaries in `docs/results/`.

## Released 64x64 amplitude-SLM benchmark

The Rice dataset's `Coherent_Data/AmpSLM_64x64` folder contains 49,152
training pairs, six test pairs, and the authors' GS and prVAMP matrices.
Score those released matrices against all test camera frames with:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
.\.venv\Scripts\python.exe scripts/audit_iccp_amplitude_release.py --dataset 'C:\Users\erik.saroyan\Downloads\TransmissionMatrices\TransmissionMatrices\Coherent_Data\AmpSLM_64x64' --output docs\results\iccp2017_amplitude_release_audit.json
```

The archived audit reports pooled held-out relative amplitude residuals of
0.382 for GS and 0.358 for prVAMP. It evaluates the released coefficients;
it does not independently refit the 64x64 transmission matrix. See
[replication status](docs/paper_replication_status.md) for that distinction.

## Meadowlark geometry experiments

The [geometry experiment protocol](docs/slm_geometry_experiments.md) describes
the 24-condition placement and footprint sweep, the matched capture scorer,
and the design for real-time adaptive phase-probe batches.
