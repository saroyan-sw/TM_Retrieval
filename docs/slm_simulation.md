# Shared-material simulation of the Meadowlark experiment

The simulator displays phase commands, propagates the complex field through a synthetic material, and records noisy camera intensities. Every layout in one material draw uses the same underlying matrix. This lets a geometry change move, resize, or group the input modes on one material instead of changing the material between conditions.

## Which matrix size we use

The underlying matrix `T` is indexed by modeled SLM cells and simulated camera pixels. The defaults divide the 1,024 × 1,024 SLM into a **64 × 64 grid of 16 × 16 physical pixels** and simulate a **32 × 32 camera**. This gives a complex **4,096 × 1,024** matrix. Those dimensions are a simulation resolution. They do not estimate the physical number of independent optical modes.

Each layout supplies a sparse projection `B` with one row per commanded macropixel and one column per simulated SLM cell. A weight is the fraction of the cell covered by the macropixel, multiplied by the modeled illumination amplitude. This handles boundaries, narrow gaps, and shaped masks even when they cut through a cell. The projection approximates the field within each cell as uniform. Use `--input-grid 128` to make the cells 8 × 8 physical pixels.

```text
B                  (macropixels × modeled SLM cells)
T                  (modeled SLM cells × camera pixels)
T_layout = B @ T   (macropixels × camera pixels)
field = X @ T_layout + background
camera = digitize(poisson(|field|²) + read noise)
```

`X` contains the complex phase commands, with one column per macropixel. Propagation is linear in the complex field. The intensity measurement discards phase, so the experiment still needs phase retrieval to estimate `T_layout` from displayed commands and captured intensities.

| Layout | Effective matrix with the default simulation camera | Effective matrix for all 96 × 96 raw lab camera pixels |
| --- | --- | --- |
| 64 blocks | 64 × 1,024 | 64 × 9,216 |
| 16 blocks | 16 × 1,024 | 16 × 9,216 |
| 4 blocks | 4 × 1,024 | 4 × 9,216 |
| Joint 128-mode layout | 128 × 1,024 | 128 × 9,216 |

Using a single polarization channel in the lab gives 48 × 48 camera samples and 2,304 matrix columns. The simulation generates the whole chosen camera frame and fits a fixed subset of output pixels by default, so fitting time stays manageable. The saved example arrays use the full simulated camera shape.

## What is simulated

The `iid` model uses spatially uniform illumination and independent complex material coefficients. The `gaussian_correlated` model uses a centered Gaussian illumination amplitude with a standard deviation of 280 physical SLM pixels and smooths the complex material coefficients across nearby input cells with a 32-pixel Gaussian kernel. The `gaussian` and `correlated` options apply those assumptions separately. These settings are synthetic choices. Comparing the two default models together changes both the beam and the material correlation, so a difference between them alone cannot identify one cause.

Each material draw sets exposure once from the original lab grid and applies it to every compared layout. A corner layout with weaker modeled illumination therefore receives fewer counts. The camera adds Poisson fluctuations, an optional Gaussian read noise, and quantization. The default 12-bit camera emphasizes retrieval before clipping. The 8-bit run below uses the lab crop dimensions and an exposure chosen to approximate the original capture's mean of 29 raw counts. It models counts as if they were photoelectrons, without a measured gain calibration. It also uses independent synthetic camera output samples and a shared coherent background. Measured optics, camera noise, and sensor correlations can change the physical result.

The fitter only sees noisy training intensities. The report scores held-out measurements and also compares the recovered predictions with noiseless synthetic images. Since the true TM is available, it reports a coefficient error after aligning the common phase separately at each fitted detector, plus the stable rank of the effective TM. Stable rank measures the spread of matrix energy across optical modes. It can be smaller than the number of commanded blocks. Training and test data use disjoint relative-phase offsets on their first two modes. The two-block case cycles through its available training offsets at large exposure budgets.

## Run the study

To generate 96 × 96 camera frames for the static layouts with fitting disabled, use

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe scripts/simulate_slm_experiment.py --data-only --suite all --camera-side 96 --input-grid 64 --models gaussian_correlated --adc-bits 8 --mean-counts 29 --budgets 3000 --test-probes 500 --repeats 1 --workers 8 --plot --output runs/slm_camera96_lab_budget_data
```

The static data-only budget defaults to 3,000 training frames and 500 test frames per layout. Each `captures/<model>/seed_<seed>/<layout>.npz` stores the phase commands and two camera arrays with shapes `(3000, 96, 96)` and `(500, 96, 96)`. The summary includes the archive paths and clipping fractions. Large splits repeat offsets within their respective pools, keeping the two-mode training and test relative phases disjoint. Both split names are kept for later fitting.

For the fitting studies, use

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
& $py scripts/simulate_slm_experiment.py --output runs/slm_simulation_core --plot
& $py scripts/simulate_slm_experiment.py --suite all --output runs/slm_simulation_all --repeats 1 --fit-detectors 8 --budgets 100 400 600 --iterations 40 --starts 2
& $py scripts/simulate_slm_experiment.py --output runs/slm_simulation_camera96 --camera-side 96 --input-grid 32 --adc-bits 8 --mean-counts 29 --models gaussian_correlated --conditions lab_grid full_panel_16_tight full_panel_04_tight --fit-detectors 12 --repeats 1 --budgets 100 400 600 --iterations 60 --starts 3 --plot
& $py scripts/simulate_slm_experiment.py --suite regional --models gaussian_correlated --output runs/slm_simulation_regional_joint --fit-detectors 12 --repeats 2 --iterations 80 --starts 3 --plot
```

`summary.json` records matrix sizes, seeds, exposure counts, and errors. Example `.npz` files include the input phase levels, captured train and test camera arrays, expected test intensities, the effective complex TM, and the coherent background. The core plot compares held-out error across probe budgets. The camera figure pairs simulated phase patterns and noisy camera images at the same exposure.

The regional schedule uses one 128-mode TM. Corner-only exposures set the inactive half of the input vector to zero. Joint exposures address both corners. The alternating and grouped arms receive the exact same noisy observations in different orders, so differences at intermediate budgets come from which observations they have seen. The scorer requires joint exposures for the fitted detector before reporting joint prediction error. Regional example files also store the active-mode mask and canonical probe index for each training exposure.

## Resumable full-camera benchmark

The sweep runs the original lab grid first and then each static layout in the capture manifest. It fits every pixel using the same nominal and matched configurations as the lab benchmark. On the 96 × 96 camera, each layout therefore has 9,216 detector pixels and 165,888 solver fits. A completed solver fit and its coefficient vector are committed together to a per-layout SQLite database.

```powershell
$py = '.\.venv\Scripts\python.exe'
$captures = 'runs/slm_camera96_lab_budget_data'
$sweep = 'runs/slm_full_camera_benchmark'
& $py scripts/run_simulation_benchmarks.py run --capture-run $captures --output $sweep --workers 16
& $py scripts/run_simulation_benchmarks.py status --output $sweep
& $py scripts/run_simulation_benchmarks.py pause --output $sweep
& $py scripts/run_simulation_benchmarks.py run --capture-run $captures --output $sweep --workers 16 --resume
```

Run the status and pause commands from another terminal while the sweep is active. The pause request lets each worker finish its current fit. After an interruption, the next invocation skips committed fits and retries any fit that was interrupted before committing. Keep the same capture manifest, solver code, and worker count for the resumed run.

## Completed runs

The core run processed 16 layouts under each of two models and three material seeds, for 96 trials. At 100 training exposures, the median held-out amplitude error relative to the noiseless synthetic camera was lower for fewer full-panel blocks in both models.

| Full-panel grid | Uniform independent model | Gaussian illumination and correlated material |
| --- | ---: | ---: |
| 64 blocks | 0.924 | 0.901 |
| 16 blocks | 0.032 | 0.030 |
| 4 blocks | 0.025 | 0.012 |

The static sweep processed all 255 static protocols under both models for one material seed, for 510 trials. A finer 128 × 128 input grid also gave lower 100-exposure errors for the 16- and 4-block grids than for the lab grid. That simulation draws its own material at the finer resolution. The 96 × 96, 8-bit camera run generated full-size frames and reported clipping separately. These comparisons quantify calibration of each layout's own input basis under the chosen model. The 4-block grid offers less spatial control than the 64-block grid, even when its fitted predictions are more accurate.

In the joint regional run, the median error after 300 exposures was 0.765 for alternating corner batches and 1.270 for grouped batches. At 800 exposures, both arms gave 0.309 once they had seen the same observations. The fully mixed arm reached 0.252 at 800 exposures and illuminated both corners on every shot.
