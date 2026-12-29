# FALCON-IR: final MOGGER (ashu × croc × kyla)

One self-contained package in the competition kit's format: **kyla**'s search, **croc**'s dense matching (Siddh Sharma) and
**Photo-View** (Ashutosh), with XoFTR in fp16 (Shaurya's checkpoints), croc's grid-scaled matcher margin and kyla's matcher
accept rule. This configuration scored **+3558 / 5000 on the 500 Pokhran frames on the stitched map** (0 wrong answers) and
**+2222 on the 251 Dahisar dev frames** (1 wrong); **+4398 / 5000 on all 500 Dahisar frames** (4 wrong).

Branch `final-mogger` = `ashuxcrocxkyla` plus: REC off by default (switch `FALCON_REC`), the LK margin 0.082 fitted on Thermal-UAV
(was 0.05, read off d1), the Photo-View tilt computed on wrapped angles and its shift limit scaled with the grid (128 m on the 8 m
grid, as croc-mogger), Jetson memory fixes taken from `jashan4` (cuFFT plan cache cleared, memory-pressure reclaim, growable allocator segments)
and a retry of a frame after a GPU allocation failure.

Given a drone's **thermal frame** (320 × 256, 16-bit), its altitude, attitude and camera model, and a rough prior position
(within 5 km), the package answers the drone's latitude / longitude on a panchromatic satellite map, or `no_match`.

The `kyla` branch keeps the previous best (kyla alone) unchanged; the research history is on `amartya`, croc's own code on `croc`,
Photo-View's original on `ashutosh`.

## Results (laptop GPU, Jetson settings forced, time limits off)

| Map | Configuration | Pokhran dev (250) | Pokhran sealed (250) | All 500 | Wrong |
|---|---|---|---|---|---|
| Stitched map (`sat_2111_2121_028m.tif`, 0.28 m, EPSG:32642) | **this package** | +1736 | **+1822** | **+3558** | **0** |
| Stitched map | the same with the d1-read LK margin 0.05 | +1736 | +1826 | +3562 | 0 |

These rows have Photo-View's fixed 64 m shift limit. With the default 128 m limit on the 8 m grid, Pokhran's 100 8 m-grid frames
score +471 instead of +465 (dev +229 / +223, sealed +242 / +242; one more answer, 0 wrong); the other 400 frames take the same path,
so the full set would be about +3564. Dahisar (all on the 2 m grid) is unaffected.
| Stitched map | the same before the Photo-View tilt fix | +1727 | +1822 | +3549 | 0 |
| Stitched map | the same before the tilt fix, with REC (`FALCON_REC=1`) | +1730 | +1822 | +3552 | 0 |
| Stitched map | the same with croc's accept rule (`FALCON_ACCEPT=croc`), before the tilt fix | **+1752** | +1789 | +3541 | 0 |
| Stitched map | the same, matcher margin 64 m on every grid | +1741 | +1795 | +3536 | 0 |
| Pokhran CartoSat-3 PAN map | the same as the row above | +1578 | +1731 | +3309 | 2 |
| Pokhran CartoSat-3 PAN map | kyla search + croc matching only (fp32 XoFTR, no Photo-View, no pose) | +1583 | +1645 | +3228 | 0 |
| Pokhran CartoSat-3 PAN map | `kyla` branch (reference) | +1518 | +1559 | +3077 | 1 |

Dahisar (CartoSat-3 map, 251 dev frames, the same seeded priors as every earlier d1 dev run): **+2222, 1 wrong** with this
package, the same with LK 0.05 (+2218 before the tilt fix); the best earlier d1 dev runs scored +2104 (`pv_d1`) and +2028.

city1 (1204 frames, Photo-View off, so the tilt fix does not apply): **+8210, 41 wrong** with kyla's rule **and REC on**;
+6977, 99 wrong with croc's accept rule.  city1 has not been run with REC off.

Time per frame on the laptop (time limits off): Pokhran mean 7.1 s, median 4.9 s (9.9 / 6.0 s before the tilt fix, which ran
Photo-View on almost every frame); Dahisar mean 4.9 s.

By altitude on the stitched map (croc's accept rule, 64 m margin run; the 128 m margin changes only 8 m-grid frames, 1500 m and up):

| Altitude | Frames | Answered | Points | Median error |
|---|---|---|---|---|
| 0–300 m | 110 | 98.2 % | +856 | 7.5 m |
| 300–1000 m | 199 | 99.0 % | +1579 | 10.9 m |
| 1000–2000 m | 159 | 88.1 % | +1042 | 23.2 m |
| ≥ 2000 m | 32 | 31.2 % | +59 | 58.6 m |

Scoring: +10 / +6 / +3 / 0 / −20 for an error within 1σ / 2σ / 4σ / 8σ / beyond, σ = √(8² + (3 · max(alt, 100) / fx)²) m;
`no_match` = 0. Simulated prior: a seeded point within 5 km of the truth (seed 2026), as for every earlier package.

### Jetson Orin Nano & Orin NX Benchmarks (2026-12-05)

**Orin Nano 8 GB (`gen_v2`, full 500-frame runs, standard timeouts):**

| Dataset | Run | Points / Score (/60) | Acc | Avail | Wrong | Mean / Max Lat | `>28.5s` |
|---|---|---|---|---|---|---|---|
| Pokhran 500 | `pk500_gen_v2_1205_0430` | **`3540 / 42.48`** | `70.80%` | `92.6%` (`463/500`) | **`0`** | `10.69s / 27.38s` | **`0`** *(vs `ba5d64c`: `3511 / 42.13`, `9` timeouts)* |
| Dahisar 500 | `d1_500_gen_v2_1205_0605` | **`4385 / 52.62`** | `87.70%` | `90.6%` (`453/500`) | **`2`** | `8.10s / 24.07s` | **`0`** *(vs `d1_500e`: `4375 / 52.50`, `4` wrong)* |

**Orin NX 16 GB (15 W Mode 2, `falcon:nx`):**

| Dataset | Config / Run | Points / Score (/60) | Avail | Wrong | Mean / p95 / Max Lat | `>28.5s` |
|---|---|---|---|---|---|---|
| Pokhran 100 (seeded) | **`gen_v3`** (`pk_100_seeded_gen_v3_nx_1205_1517`) | **`707 / 42.42`** | **`93/100`** | **`0`** | **`11.51s / 24.20s / 25.60s`** | **`0`** |
| Pokhran 100 (seeded) | `gen_v3` no-timeout (`FALCON_TIMES=999...`) | `707 / 42.42` | `93/100` | `0` | `13.39s / 42.50s / 48.40s` | `11` |
| Pokhran 100 (seeded) | Drive `falcon-ir:jetson` (`newdrive`) | `683 / 40.98` | `90/100` | `0` | `12.80s / 28.50s / 28.90s` | `2` (`7` harness) |
| Pokhran 113 (unseeded) | `gen_v2` (`pk_100crit_nx_1205_1320`) | **`745 / 39.56`** | `99/113` | `0` | `13.74s / 25.00s / 26.40s` | **`0`** |
| Pokhran 113 (unseeded) | `ba5d64c` (`pk_100crit_ba5d64c_nx_1205_1352`) | `690 / 36.64` | `92/113` | `0` | `14.16s / 28.50s / 28.70s` | `4` |
| Dahisar 100 (`feat2`-only) | `gen_v2` (`d1_100_nx_1205_1246`) | **`862 / 51.72`** | `90/100` | `1` | `10.49s / 18.00s / 24.90s` | **`0`** |
| Pokhran rest-400 (seeded) | `gen_v3` (snapshot before slot closed) | *(in progress)* | `122/133` (`91.73%`) | — | `11.64s / 24.90s / 27.20s` | **`0`** |

**Key Jetson Analysis (`gen_v3`):**
- **Tiled search FFT on 15 W NX (`SEARCH_TILE=4096, SEARCH_CH=1`):** Untiled `0 / ch=4` saturated shared LPDDR5 bandwidth under the 15 W power cap; `4096 / 1` cut `search` latency on the 12 slowest frames from `11.97s` → `9.72s` mean (`23.73s` → `13.05s` max) and gained **`+24 pts`** (`707` vs `683`) with `0` timeouts vs `falcon-ir:jetson`.
- **Stage budgets cost `0` points:** `gen_v3` (`707 / 42.42`, `0` timeouts) matched `FALCON_TIMES=999,999,999,999` (`707 / 42.42`, `11` frames `>28.5s`) to the exact point while saving `189 s` over 100 frames.
- **RAM scaling & large-map safety:** `>= 12 GiB` integrated GPUs (Orin NX) use `LK_CAP=2.4e7` and `CACHE_MODE="keep"`, while `< 12 GiB` (Nano) use `LK_CAP=6e6` and `CACHE_MODE="tiered"`. Maps use demand-paged `np.memmap` (only search-window pages enter RAM) with `reclaim()` backstops at `MemAvailable < 30%` or `RSS > 48%`.
- **CPU0 IRQ isolation:** `_avoid_cpu0()` in `code/run` and `--cpuset-cpus` in `tools/jetson_run.sh` keep worker threads off `CPU0` (JetPack 6 PCIe/NVMe MSI IRQs).

Caveats, stated plainly:
- **Jetson: only a 20-frame run on an Orin Nano 8 GB (not the Orin NX 16 GB of the evaluation), before the memory fixes:**
  TensorRT LoFTR in use (about 0.3 s per pair against 0.7 s in fp32 torch), but +63 with 10 of 20 answered (the laptop: +129,
  20 of 20). The board ran out of RAM and swapped (free memory about 100 MB, 2.4 GB of swap): 5 frames hit the Jetson GPU
  allocation assert (NVML) and 4 timed out, 3 of them in a search slowed by swapping. The memory fixes (laptop: same answers on
  48 frames, peak reserved GPU memory 1.59 -> 1.34 GB) and the retry after an allocation failure (tested with injected errors)
  have **not been run on a device yet**.
- **Pokhran's sealed half was looked at for every comparison above**, not once. Choices were made on the dev half (Photo-View:
  dev unchanged, kept for sealed / all; pose: ±0; 128 m margin: dev +11, sealed −6), except the accept rule (dev −22,
  sealed +33), chosen for city1 (+1233, 58 fewer wrong answers).  REC off and the tilt fix were judged on Pokhran and Dahisar
  together (both bug fixes or ties).
- Dahisar, all 500 frames (seeded priors within 5 km, as for every earlier d1 run): **+4398 / 5000 (52.8 / 60), 4 wrong** (dev
  +2222, other half +2176), 458 answered, laptop, time limits off. Choices were checked on the dev half only, so the other half
  (+2176) is the more independent figure.
- The 128 m margin row re-ran only the 100 frames on the 8 m grid; the other 400 frames take the same code path as the 64 m run.

## How it works (one frame)

| Step | What happens | Resolution |
|---|---|---|
| 1. Ortho templates | the thermal frame projected with the pose onto flat ground at `alt`, north-up, anchored at the prior | 2 m and 1 m |
| 2. Grid | 2 m if the 2 m template's long side ≤ 1000 px, else 4 m, else 8 m (decided by template size, so by altitude, lens and tilt) | 2 / 4 / 8 m |
| 3. Search (kyla) | **A** (`sf_struct_20kdrop.pt`) + **marm** (`sf_marm.pt`), 0.5 / 0.5 masked FFT NCC over a window of 5 km + 600 m + the template's extent around the prior; 8 m grid: the scale-fine-tuned pair (`sf_gsd_*.pt`); top 10 with suppression 20 m / 50 m | window ≈ 5600–6700 px at 2 m |
| 4. Rerank (below 150 m) | model A on each candidate's map crop | 2 m |
| 5. Matching (croc, Siddh's settings) | 1 m crop = template + margin (64 m; **128 m on the 8 m grid**), CLAHE, long side 640 px. Below 150 m: fine-tuned LoFTR (`loftr_ft_step3000.ckpt`, threshold 0.1) with the city1 gap + inliers rule, then XoFTR. From 150 m: **XoFTR** (`xoftr_ft_best` below 250 m, `xoftr_ft_ms_best` above; **fp16**), then MINIMA-LoFTR. Accept (kyla's rule, every matcher): gap + inliers score ≥ 1 (below 150 m the city1 rule 0.939 / 0.0124, from 150 m 1.354 / 0.052); with `FALCON_REC=1` the inliers count minus half those of the best passing rival > 100 m away; stop early at S ≥ 1.8 and ≥ 35 inliers. (`FALCON_ACCEPT=croc`: candidate 0 with ≥ 15–16 inliers, else the most inliers if ≥ 14 and ≥ 1.7–1.8 × the best rival > 50 m away.) RANSAC max(5 m, 3 px); gates scale 0.88–1.14, rotation ≤ 10°, shift ≤ margin | 640 px long side |
| 6. Pose | PnP on the matcher's inliers in raw image pixels; kept if ≤ 40 m away and 0.7–1.5 × `alt` | 320 × 256 |
| 7. Fallbacks | LK on model A's features (2 / 4 m; margin over the best rival > 50 m ≥ 0.082, fitted on the Thermal-UAV calibration frames), then MIND (margin ≥ 0.0449, fitted on Thermal-UAV); else `no_match` | frame's grid |
| 8. Photo-View (Ashutosh) | on no answer or tilt ≥ 10° (pitch and roll wrapped to ±180° first): the 1 m map rendered into the **raw camera view** at each of the top 5 candidates, XoFTR against the raw thermal frame, homography RANSAC (4 px, ≥ 16 inliers), PnP; accepted at ≥ 1.7 × the best rival > 50 m away, height 0.75–1.35 × `alt`, shift ≤ 64 m (128 m on the 8 m grid), and (no earlier answer, or ≥ 25 inliers) | 320 × 256 |

**Time limits** (`FALCON_TIMES`, seconds into a frame): no new matcher candidate after 18, LK not after 21, MIND not after 22,
answer by 28.5; Photo-View checks the same deadline. Laptop runs set `FALCON_TIMES=999,999,999,999`.

## Layout

```
code/run                 serve loop the harness calls
code/preprocess          offline map preprocessing: 1 / 2 m map, validity, search features at 2 / 4 / 8 m
code/falcon/             config.py (every setting and switch), pipeline.py (per-frame driver), search.py, model.py, geom.py,
                         cmatch.py (croc's matching: LoFTR / XoFTR stages, accept rules), photoview.py (Photo-View),
                         matcher.py + trt_loftr.py (TensorRT LoFTR fronts), lk.py, mind.py, pose.py
code/MINIMA/             LoFTR / MINIMA / XoFTR model code (third party)
models/                  checkpoints (below); the two TensorRT ONNX fronts are not in git (tools/export_onnx.py)
tools/                   preprocessing, local test, Jetson helpers
```

| Model file | Used for |
|---|---|
| `sf_struct_20kdrop.pt`, `sf_marm.pt` | search on the 2 and 4 m grids |
| `sf_gsd_20kdrop.pt`, `sf_gsd_struct.pt` | search on the 8 m grid |
| `loftr_ft_step3000.ckpt`, `ft_rule_fusemarm.json` | matcher below 150 m and its accept rule |
| `minima_loftr.ckpt` | second matcher from 150 m |
| `xoftr_ft_best_fp16.ckpt`, `xoftr_ft_ms_best_fp16.ckpt` | XoFTR below / from 250 m and Photo-View (fp16 copies of croc's weights) |
| `xoftr_ft_best.ckpt`, `xoftr_ft_ms_best.ckpt` | the same in fp32 (only with `FALCON_XOFTR_HALF=0`) |

## Running it

As for the `kyla` package. Map preprocessing once on a laptop GPU, then copy to the device:

```bash
tools/preprocess_laptop.sh <folder with the map GeoTIFF(s)> <out>/preprocess
```

```bash
python3 tools/check_valid1.py <out>/preprocess
```

```bash
tools/push_preprocess.sh <out>/preprocess <user>@<jetson>:/path/to/preprocess
```

The stitched map (21.4 GB GeoTIFF, 23.1 × 36.3 km) gives a 9.5 GB preprocess folder (about 9 min on a laptop GPU).

Local test (no Docker; `FALCON_DATA` holds `preprocess/` and `models/`):

```bash
cd code && FALCON_DATA=<data root> FALCON_TIMES=999,999,999,999 python3 ../tools/serve_local.py $PWD/run <dev>/metadata.csv <dev>/images <out folder>
```

Image and Jetson: export the TensorRT fronts (`tools/export_onnx.py`), build `falcon:trt` from the kit's `starter-arm64` base,
self-test with `tools/trt_selftest.py`, then run the harness with `tools/jetson_run.sh <name> <dataset dir> <preprocess dir>`
(without `--run-preprocess`). XoFTR needs only einops, yacs and yaml, already in the image.

**Memory (Jetson; no effect on answers):** `code/run` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before torch
loads (the harness passes no environment; jashan4's extra `max_split_size_mb:64` was left out: it doubled the peak reserved
memory). After the search and after every frame: gc, cuFFT plan cache cleared, CUDA cache emptied; when the machine has
< 2.6 GB available (or this process > 3.6 GB resident) also the map memmaps' pages dropped (`madvise`) and `malloc_trim`.
A frame that fails on a GPU allocation (the Jetson's NVML assert) is retried once, within its own deadlines, if >= 10 s are
left; every error is logged with the file, line and function it came from.

## Switches (environment; defaults are the +3562 settings)

| Variable | Default | Meaning |
|---|---|---|
| `FALCON_ACCEPT` | kyla | matcher accept rule: `kyla` (gap + inliers) or `croc` (croc's inlier counts, the +3541 settings) |
| `FALCON_REC` | 0 | 1 = REC in the kyla rule (inliers minus 0.5 x the best passing rival > 100 m away) |
| `FALCON_PV_SHIFT_G` | 1 | Photo-View shift limit max(64, 32 x grid step) m (128 m on the 8 m grid); 0 = fixed 64 m |
| `FALCON_PV_GATE` | 0 | 1 = skip Photo-View when the matcher's answer clears the early-exit bar (S ≥ 1.8, ≥ 35 inliers); never measured |
| `FALCON_PHOTOVIEW` | 1 | Photo-View after the matcher and fallbacks |
| `FALCON_XOFTR_HALF` | 1 | XoFTR in fp16 (`*_fp16.ckpt`); 0 = fp32 |
| `FALCON_POSE` | 1 | pose refit of a matcher answer |
| `FALCON_MARGIN_G` | 1 | matcher margin and shift cap 128 m on the 8 m grid (64 m on 2 / 4 m); 0 = 64 m everywhere |
| `FALCON_TIMES` | 18,21,22,28.5 | matcher / LK / MIND start limits, frame answer limit (s) |
| `FALCON_TRT` | 1 | TensorRT LoFTR fronts on the Jetson |
| `FALCON_SEARCH_TILE`, `FALCON_SEARCH_CH`, `FALCON_LK_CAP` | Jetson: 4096 / 1 / 6e6 | memory only; same scores up to float rounding |
| `FALCON_O1_CAP` | 0 | keep 0: the matcher always crops the 1 m map |

## Credits

- kyla search, LK / MIND, serve loop, Jetson work: `kyla` branch.
- Dense matching (fine-tuned XoFTR, accept rules, grid-scaled margin): Siddh Sharma, branch `croc`.
- Photo-View (`render_sat_photoview`, `photoview_pnp`) and the REC rival discount: Ashutosh, branch `ashutosh`.
- Jetson memory measures: jashan, branch `jashan4` (`3999893`); the Photo-View tilt wrap was also fixed by Siddh on `croc-mogger`.
- fp16 XoFTR checkpoints: Shaurya, branch `shaurya`.
