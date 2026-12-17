# Meadowlark macropixel geometry experiments

Measure how physical macropixel placement and footprint affect the number of probes and elapsed time needed to calibrate a transmission matrix (TM). Conditions with the same mode count use paired logical phase-probe vectors. Placement changes the physical pixels controlled by each input coefficient.

The lab archive and the new study answer different questions about the input patterns. [Original phase controls, hypotheses, and comparison plan](slm_experiment_question.md)

The shared-material simulation projects each layout onto a common synthetic matrix and generates camera frames for phase retrieval. [Simulation design and matrix sizes](slm_simulation.md)

## Geometry sweep

Cross all four placements with all six footprints for 24 conditions per block.

| Placement | Physical displacement from the regular grid |
| --- | --- |
| Grid | Center each macropixel in its 128 × 128 cell |
| Zigzag | Alternate vertical offsets of −16 and +16 pixels across columns |
| Shear | Increase the vertical offset from −16 to +16 pixels across each row |
| Jittered | Draw horizontal and vertical offsets within ±16 pixels with a recorded seed and zero net displacement |

The footprints are a 60 × 60 square, 40 × 90 and 90 × 40 rectangles (height × width), and rasterized disks, diamonds, and hexagons. Every mode uses exactly 3,600 physical pixels with equal populations on the two carrier-grating column parities. Optical throughput can vary with beam illumination, diffraction, or device response. Record camera brightness, saturation, and available power measurements. [Practical considerations for high-fidelity wavefront shaping experiments](https://doi.org/10.1088/2515-7647/ad5775)

Each block uses 600 calibration probes, 200 independent test probes, dark frames, and fixed probes repeated at the beginning and end of each capture. Within a block, use the same camera crop, polarization, exposure, LUT, illumination, and scatterer state across conditions. Condition order is randomized within each block. Repeat the full block with different `--block` values to vary probe seeds, order, and the jitter realization. Treat blocks as the experimental replicates when reporting uncertainty.

## Block size, padding, and spatial distribution

Set `--suite spatial` in `prepare` for a 24-condition block, with 64 square macropixels in every condition. Use `--suite size` for a 13-condition block that prioritizes size. The two size series share conditions where their physical layouts coincide.

| Comparison | Values | Control |
| --- | --- | --- |
| Size at fixed pitch | Sides of 32, 48, 56, 72, 88, 104, and 120 pixels | Centers stay on the same 128-pixel pitch |
| Size at fixed gap | The same seven sides | Adjacent blocks have an 8-pixel edge-to-edge gap. The centered array expands as blocks get larger |
| Padding | Gaps of 0, 8, 16, 32, 48, and 72 pixels | Square side stays at 56 pixels. The centered array expands as the gap grows |
| Distribution | Spread grid, compact center, each of the four corners, four corner clusters, filled disk, and annulus | Each footprint is a 56 × 56 square. Corner arrays are translations of the compact centered array |

The size series controls center pitch in one comparison and inter-block gap in the other. Size, spacing, and array extent are geometrically linked, so use both curves to interpret a size trend. The disk and annulus use a square sampling lattice inside circular regions. The annulus leaves the center empty. Equal physical area in the distribution sweep holds the number of addressed SLM pixels fixed. Camera throughput can still change if a layout samples a different part of the illumination profile. Compare the held-out residual together with brightness, clipping, and drift under the shared exposure. `prepare --plot` produces individual previews for size, padding, and distribution.

## Crossed sweep with fewer, larger macropixels

Use `--suite factorial` for all 108 combinations of the four mode-count and size pairs, three padding levels, and nine distributions. The size pairs fit all nine distributions, including the corners of the 1,024 × 1,024 SLM.

| Macropixels | Square side |
| --- | --- |
| 64 (8 × 8 for regular grids) | 32 px |
| 36 (6 × 6) | 52 px |
| 16 (4 × 4) | 96 px |
| 4 (2 × 2) | 224 px |

The padding levels are 0, 16, and 32 pixels. They give the exact neighboring gap in the compact grids and corner strips. The spread, clustered, disk, and ring layouts can have wider spacing from their placements. Each protocol and image sheet reports the minimum gap along the axes that separate the closest squares. The nine distributions are the spread grid, compact center, all four corners individually, four corner groups, a disk, and a ring. The four-mode disk and ring use four sites on the cardinal axes at different radii.

The suite also includes 12 full-panel reference grids with 64, 36, 16, or 4 modes, crossed with gaps of 0, 32, and 96 pixels. They use the largest even-sided squares that fit across the SLM for each gap. With zero gap, the 16-mode grid uses 256 × 256 squares and the four-mode grid uses 512 × 512 squares. The four-mode reference with 96 pixels of padding uses 464 × 464 squares. At a given mode count and padding, the main factorial conditions share a square size and the full-panel reference uses its own size.

`prepare --plot` writes one sheet per distribution and for the full-panel reference, plus 120 individual 1,024 × 1,024 PNGs in `slm_layout_images.zip`. Use `geometry_factors` in each protocol or `factors` in the manifest to select conditions programmatically. Scores compare fixed exposure budgets and report probes per mode for comparisons across different TM dimensions. The full-panel references show the effect of changing mode count and block size over the whole aperture. The factorial sweep tests that tradeoff across different placements and padding levels.

## Wide gaps, corner pairs, and irregular positions

Use `--suite placement` for 86 additional conditions. To put them in the same folder as the 120 factorial layouts, use `--suite placement --append` with the original output path and block number. `manifest.json` lists the factorial acquisition plan and `manifest_placement.json` lists the placement acquisition plan. Use the corresponding manifest for each scoring run. `--plot` writes the combined image archive to `slm_all_layout_images.zip` when the factorial image archive is present.

Each PNG shows the complete SLM. Gap labels give the shortest straight-line distance between the edges of any two blocks, in SLM pixels.

| Family | Conditions |
| --- | --- |
| Sparse gap series | Two, three, or four 160 × 160 blocks with minimum clearances of 128, 256, 384, or 512 pixels. Each combination has an ordered and a jittered version |
| Single corners | Four blocks in each of the four corners, with ordered and jittered versions |
| Corner pairs | Three blocks in each of two corners, captured together. Both diagonals and all four edge pairs have ordered and jittered versions |
| Irregular spread | Two seeded samples for each of four, six, and eight blocks, placed across the panel without a grid |
| Denser irregular spread | Two seeded samples each at 12, 16, 24, 36, 48, and 64 blocks |
| Perturbed geometry | Rings, filled disks, spread grids, and four clusters at 16, 36, and 64 blocks, each with mild and strong offsets |

The sparse and corner jitter moves block positions by up to 76 pixels per axis. The perturbed geometries start from the corresponding medium-padding factorial layout. Mild and strong offsets move each block by up to 35% or 72% of its width per axis while preserving clearance. The seed and actual gaps are stored in each protocol. Positions stay fixed through each capture. `prepare --plot` writes 11 comparison sheets and 86 individual PNGs in `slm_placement_images.zip`.

Each capture uses 128 calibration probes and 64 held-out probes. The two-block basis has 255 discrete relative phase settings. These protocols sample the relative phase between the first two blocks without replacement across calibration, test, repeat, and light-check probes, while varying their common phase. The scorer selects default budgets from 16, 32, 64, 80, 96, and 128 probes, using budgets greater than the largest mode count in the comparison.

## Alternating regions with one transmission matrix

Set `--suite regional` in `prepare` and score that capture block separately. The input vector has 128 columns in a single fixed physical basis. The first 64 are the top-right patch and the next 64 are the bottom-left patch. Each patch uses 56 × 56 squares with 8-pixel spacing. Capture files record the active modes and canonical probe index for every training frame. The scorer assigns a zero field coefficient to an inactive mode.

| Condition | Sequence of 100-frame training batches |
| --- | --- |
| Alternating | A, B, A+B, A, B, A+B, A, B |
| Grouped | A, A, A+B, A, B, A+B, B, B |
| Fully mixed | A+B in every batch |

Even blocks use top right as A, and odd blocks use bottom left. The alternating and grouped schedules use the same 800 physical probes in different orders. The A+B batches provide interference measurements that constrain the relative phase between regions. All three conditions use the same 200 held-out A+B probes. The scorer reports paired residuals once there is a usable joint fit in every compared arm. It reports joint-probe counts and the shared detector coverage at each training budget. Fully mixed displays twice as many active macropixels per frame as a regional probe, so read that comparison as efficiency per exposure and examine the accompanying brightness and clipping measurements.

## Acquire and score one block

Run from the repository root on the lab PC. Start with the device check and inspect the first geometry capture with `smoke-report` for signal, frame alignment, and drift. Confirm that the exposure is suitable across footprints before collecting the comparison block. The commands below use Matplotlib for the optional figures. [Lab acquisition setup](lab_acquisition.md)

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = 'runs/slm_geometry_block_0'
$suite = 'geometry'
$simulate = $false
$deviceArgs = @()
if ($simulate) { $deviceArgs = @('--simulate') }
$env:OPENBLAS_NUM_THREADS = '1'
& $py scripts/run_slm_geometry.py prepare --suite $suite --block 0 --output $root --plot
$plan = Get-Content "$root/manifest.json" -Raw | ConvertFrom-Json
foreach ($condition in $plan.capture_order) {
    & $py -m tmbench acquire @deviceArgs --protocol "$root/$condition.json" --output "$root/captures/$condition"
    if ($LASTEXITCODE -ne 0) { throw "Capture stopped at $condition" }
    if (!$simulate) {
        & $py -m tmbench smoke-report "$root/captures/$condition" --full-protocol "$root/$condition.json"
        if ($LASTEXITCODE -ne 0) { throw "Review the capture report for $condition" }
    }
}
$captures = @($plan.capture_order | ForEach-Object { "$root/captures/$_" })
& $py scripts/run_slm_geometry.py score @captures --output "$root/summary.json" --plot
```

The scorer fits each TM at 100-probe increments with Gerchberg–Saxton, three seeded starts, and one coherent-background coefficient per detector. It selects the start with the lowest training residual. It subtracts the dark mean at each selected detector when a dark capture is available. It uses the same 32 camera locations from one polarization channel and the same unsaturated observations across conditions. The curves share detector support across budgets. The report includes finite fit counts, retained observations, pooled held-out relative amplitude residual, a constant train-mean-intensity baseline, paired differences, and fit and capture times. First-to-last-frame time covers the saved calibration frames. Use separate full-loop timing for any real-time claim.

Compare each placement with the grid at the same footprint and each footprint with the square at the same placement. Lower residual at a fixed budget indicates better speckle prediction. Also report the budget and time to reach a residual target set before the comparison, and report if any condition fails to reach it. Each geometry defines its own physical input basis. If the application is image retrieval or focusing, measure that task on common physical targets before choosing the geometry for it.

Set `$simulate = $true` for a dry run. Default simulated counts include some clipped pixels. The scorer masks those observations, and `smoke-report` can flag their saturation. The simulator uses the same random TM in logical mode coordinates for every geometry. Physical layout effects require the Meadowlark and camera measurements.

## Adaptive batches after the geometry sweep

Start this phase on one geometry selected from the physical results. Treat **100 probes as the update interval** and assess when the initial TM is usable. In a replay of the repository’s existing 64-mode capture, the 100-probe residual was 0.962 versus 0.444 for constant mean intensity. The first tested budget that beat the baseline was 400 probes (0.339 versus 0.443). At 600 probes the residual was 0.249. This archive used the legacy footprint. To reproduce the replay, pass `data/lab_random_phase_64_002.zip` as the only capture to `score`.

1. **Initialize.** Display random phase probes in 100-probe batches. Fit a TM ensemble on the cumulative probe and measurement pairs. Score the fits on a small fixed set of measured validation probes. Set the switch to adaptive selection from the observed validation curve. Keep independent audit probes for the final comparison.
2. **Choose the next batch.** Pre-generate a library of valid phase probes for the chosen geometry. Predict camera amplitudes for each candidate with several recent TM estimates. Rank candidates by prediction disagreement over stable detectors and pick a diverse batch within the calibrated intensity range. Compare with random selection and a fixed diversity-based ordering to measure the value of camera feedback.
3. **Measure the reward.** Show the selected probes, update the cumulative TM fits, and compute `previous validation residual − new validation residual`. Count validation exposures in the measurement budget and keep the audit measurements outside policy development. Compare policies on independent sessions at equal total exposures and equal elapsed time.
4. **Train a policy offline if the adaptive baseline improves on the controls.** Record candidate features, measured outcomes, and the validation improvement per batch. A first learned policy can rank a small set of candidate batches using the current residual, predicted disagreement, diversity, and recent drift. Replay only candidates whose responses were captured in the same session. Split development and evaluation by acquisition session. Deploy a fixed scorer for inference on the lab system.
5. **Measure the deadline on the lab system.** Profile camera transfer, the TM update, batch selection, rendering, and SLM upload. Measure median and 95th-percentile latency from the last frame in a batch to the next batch being ready. Set the deadline from the measured capture cadence and repeat-probe decorrelation. Use the precomputed random batch if a decision misses that deadline. Repeat the validation probes over a time range that covers both batch capture and computation. [Practical considerations for high-fidelity wavefront shaping experiments](https://doi.org/10.1088/2515-7647/ad5775)
