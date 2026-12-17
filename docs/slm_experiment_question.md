# What the SLM geometry experiment tests

**Can we calibrate a transmission matrix that predicts new camera images with fewer displayed probes by changing the physical SLM basis?** The original run supplies the baseline and an example of the phase probes. The new runs change which SLM pixels each input coefficient controls. Repeat the old layout in the new session so that drift or realignment between sessions does not become part of the geometry comparison.

## What changed in the lab capture

The Meadowlark used the same 8 × 8 array throughout the run. Each 128 × 128 cell had a 5-pixel gap on its leading edges, leaving a 123 × 123 active square. Each displayed training probe assigned one phase code to each of the 64 squares. The code range was 0–254. The renderer applied the same alternating-column carrier grating to each probe. Changes between frames came from changing those 64 phase codes. The camera recorded the resulting intensity image for each displayed probe.

The archive contains 3,000 training probe/image pairs and 500 separate test pairs. A sample in the training stack is one exposure taken while all 64 blocks are addressed. From probe 1 to probe 2, 63 of the 64 phase codes changed. For one detector, a simplified model is

```text
intensity for probe p ≈ |sum over modes m of T[m] exp(i phase[p, m]) + background|²
```

Fitting `T` means finding the complex coefficient for each input mode at that detector. Repeating the same procedure across detector pixels yields the TM for that layout. Hold out probes to check whether it predicts new speckle images.

## What counts as a degree of freedom

An independently commanded macropixel contributes one phase control per exposure and one complex TM coefficient per detector. A larger square covers more SLM pixels under that command. The pixels inside it share the command. A phase-only vector with no coherent reference has one common phase ambiguity, so `N` commanded phases give `N − 1` relative phases. A fixed coherent background can make a common phase change observable in intensity, and the geometry scorer includes a background term.

| Example | Phase controls per fully active frame | Relative phases in the ideal reference-free model |
| --- | ---: | ---: |
| Original lab grid | 64 | 63 |
| A 64-block ring or jittered grid | 64 | 63 |
| A 36-block layout | 36 | 35 |
| A 16-block layout | 16 | 15 |
| A 4-block layout | 4 | 3 |
| A 2-block layout | 2 | 1 |

Position, padding, and footprint are configuration choices held fixed during each static capture. Moving or reshaping the same number of macropixels changes the physical basis while preserving the number of phase controls. The alternating-corner schedule is a separate experiment with 128 TM modes. A corner-only frame addresses 64 of those modes, and a joint frame addresses all 128.

## Comparisons that answer the question

| Comparison | What is held fixed | Hypothesis |
| --- | --- | --- |
| Translate a compact 64-block grid from the center into each corner | Same phase vectors, block size, spacing, and mode count | Some positions produce a TM that predicts held-out camera images more accurately at the same exposure budget. Record measured brightness and clipping to help interpret the result |
| Change spacing or perturb an ordered layout at a fixed mode count | Same phase vectors and macropixel footprints | The spatial arrangement changes the held-out error curve. A gap sweep also changes the array extent. Jitter alters individual gaps, so report both the coordinates and the measured gaps |
| Tile the same full aperture with 64, 16, or 4 square blocks | Same aperture, detector readout, and exposure settings | Fewer, larger blocks may reach a useful prediction error with fewer exposures. They also offer fewer independently controllable spatial modes |

For the first lab block, repeat the original grid and run the full-panel 64-, 16-, and 4-block series to measure the size and mode-count tradeoff. Use the compact center and its corner translations for the fixed-mode placement comparison. Randomize the capture order across repeated blocks and keep the exposure, crop, polarization, and calibration solver consistent. Record dark frames and repeated probes to check for noise and drift. Each layout needs its own calibration and its own measured responses to the same held-out command sequence when mode counts match.

Use held-out relative amplitude error as the primary calibration measure. Plot it against the number of displayed training probes, and record the time or probe count to reach a target set before the experiment. Also plot error against probes per mode when mode counts differ. At 128 exposures, the 64-block condition has 2 probes per mode and the 4-block condition has 32. The full 3,000-probe lab training set had 46.875 probes per mode. A 4-block layout can be easier to calibrate and still be too coarse for the intended imaging task. If the aim is image retrieval, compare the actual reconstruction on common physical targets as its own endpoint.

To regenerate the contact sheets and comparison figures from the stored capture, run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts/plot_lab_phase_probes.py --output runs/lab_phase_probe_gallery
```
