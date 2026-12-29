// ============================================================================
//  FALCON-IR — adjusted to the Inter IIT template
// ============================================================================

#import "template.typ": *

#show: interiit-report.with(
  ps-title: [FALCON-IR: Cross-Modal UAV Thermal Geo-Localisation on Panchromatic Satellite Maps],
  ps-short-title: [FALCON-IR],
  subtitle: [Fourier-Accelerated Learned Cross-modal Ortho-matching Network for InfraRed],
  ps-provider: [ideaForge],
  team-code: "2259",
  report-kind: "End-Term Report",
  page-limit: 10,
  abstract: [
    Unmanned Aerial Vehicles (UAVs) conducting Intelligence, Surveillance, and Reconnaissance (ISR) missions rely heavily on Global Navigation Satellite Systems (GNSS) for position estimation. When GNSS is jammed, spoofed, or unavailable, recovering an absolute position fix by matching onboard Long-Wave Infrared (LWIR) thermal imagery against stored daytime optical or panchromatic (PAN) satellite maps becomes critical, yet remains severely challenged by cross-modal appearance gaps, seasonal variations, low-texture terrain, and strict onboard compute budgets. To address the ideaForge UAV Visual Geo-Localisation Challenge, we present _FALCON-IR_ (Fourier-Accelerated Learned Cross-modal Ortho-matching Network for InfraRed), a single-frame geo-localisation and self-aware abstention pipeline informed by the semantic cascade consensus paradigm of SCC-Loc. Operating over a $100 "km" times 100 "km"$ reference region with a $5 "km"$ inertial prior, FALCON-IR achieves $+3336 / 5000$ points ($40.0 / 60$, $4.9 "m"$ median error, only 1 wrong answer) and runs in $10.3 "s"$ mean latency on an NVIDIA Jetson Orin (15 W mode), within the $30 "s"$ operational limit.
  ],
  keywords: (
    "GNSS-denied navigation",
    "thermal-to-optical matching",
    "UAV geo-localisation",
    "cross-modal registration",
    "edge deployment",
  ),
)

// ---- body starts here (two-column) ----------------------------------------

#twocol[

= Introduction

#par(first-line-indent: 0pt)[
  This paper addresses the challenge of GNSS-denied, single-frame cross-modal UAV visual geo-localisation by introducing an edge-deployable framework that bridges raw non-radiometric thermal (LWIR) imagery and daytime panchromatic (PAN) satellite reference maps. In accordance with the ideaForge Problem Statement (Inter IIT Tech Meet 15.0), each test case provides an independent $320 times 256$ 16-bit LWIR frame from a hard-mounted, non-gimbal-stabilised nadir camera ($92 degree$ nominal horizontal FOV), accompanied by altitude ($100$–$3000 "m"$), ZYX FRD-to-NED attitude, and a noisy WGS84 prior within $5 "km"$ of the true position inside a $100 "km" times 100 "km"$ reference region. Because the competition scoring mechanism awards $+10$ points for fixes within $1 sigma$ (where $sigma = sqrt(8^2 + (3 "GSD")^2) "m"$) and penalises large errors ($> 8 sigma$) with $-20$ points while assigning $0$ to "no match", a robust localiser must be both spatially accurate and self-aware enough to abstain on ambiguous terrain. Moreover, the entire pipeline must execute within $30 "s"$ per frame on an NVIDIA Jetson Orin NX 16 GB (512 GB NVMe SSD) in 15 W power mode.
]

Building upon the semantic cascade consensus insights of SCC-Loc [1] and benchmarked across Thermal-UAV, Boson-nighttime, [3], and the Dahisar development dataset (Airbus Pléiades Neo 6-band and CartoSat-3 PAN), our contributions are threefold:
#enum(
  indent: 0.5em,
  [We propose _FALCON-IR_, a unified coarse-to-fine ortho-matching architecture that decouples offline satellite map preparation from online GPU-accelerated inference, pairing a 47k-parameter-per-branch LCN-normalised CNN with FFT masked NCC, MINIMA-LoFTR Multi-Heading and PnP Pose Refinement.],
  [We design a four-stage sequential reject cascade—comprising a physical Geometric Gate, a calibrated linear classifier Score $S$, Deep Lucas–Kanade (LK) feature alignment, [14] and Modality Independent Neighbourhood Descriptor (MIND) self-similarity verification [12]—that enforces near-zero false-positive risk under the $+10 / -20$ asymmetric scoring regime.],
  [We conduct rigorous end-term evaluation, ablation studies, target-domain pseudo-IR simulation (TherA [4] with a 16-bit sensor stack) along with real IR testing, and embedded profiling on NVIDIA Jetson Orin 8 GB hardware at 15 W, demonstrating real-time edge feasibility with $10.3 "s"$ mean end-to-end latency and $6.6 "GiB"$ peak unified memory.],
)

// =========================================================================

= Pipeline Components

== Camera Geometry & Orthorectification

Euler angles (FRD body → NED world) and the camera-to-body mount matrix (RCB) are composed into an ESD (East-South-Down) projection. Raw thermal pixels are undistorted (Brown-Conrady $k_1 dots k_3$, $p_1, p_2$) and projected onto a flat ground plane at $z = "alt"$ to produce a north-up orthorectified thermal patch (_ortho_) plus a boolean valid-pixel mask (_valid_). The UAV optical centre (_anchor_yx_) is tracked explicitly inside _ortho_ so final predictions report where the UAV is, not just the centre of the ground footprint.

panel(title: [Rationale])[
  - Undistortion and coordinate alignment remove wide-angle thermal lens warping.
  - Tracking the true nadir anchor ensures localisation models report where the UAV actually is.
  - Projecting onto a flat ground plane at $z = "alt"$ creates a uniform metres-per-pixel scale across varying flight heights, while the valid mask prevents algorithms from processing empty padding around tilted trapezoidal footprints.
]

== Cross-Modal Structure Channels & SharedFeature

Before neural encoding, both modalities are converted into illumination- and modality-invariant structure channels: (i) MIND, an 8-neighbour self-similarity descriptor that encodes local structural edges rather than raw intensity; (ii) log-Gabor amplitude, 6-orientation frequency-domain edge/texture responses over multiple wavelengths; and (iii) multi-scale LCN, a local zero-mean, unit-variance normalisation
$ "LCN"_s (I) = (I - mu_s (I)) / (sigma_s (I) + epsilon), $
where $mu_s$ and $sigma_s$ are the Gaussian-weighted local mean and standard deviation over the valid mask at scale $s$. A lightweight dual-branch fully convolutional network, _SharedFeature_, maps the thermal and satellite structure channels into a shared $C$-channel embedding space ($C = 4$ in the distilled student). It is trained with a contrastive InfoNCE / NCC objective so that matching locations align in dot-product (correlation) space, which lets Stage 1 evaluate all candidate positions with a single FFT masked NCC.

panel(title: [Rationale])[
  - Thermal emission and optical reflectance share geometry but not intensity, so self-similarity and phase-based edge responses compare structure rather than brightness.
  - LCN removes residual illumination and contrast differences, and the valid mask keeps `nodata` and padding out of the statistics.
  - Separate modality branches absorb the appearance gap, while the shared embedding space keeps matching a plain correlation.
]

== Three-Stage Search Pipeline and Distilled Stage-1 Encoder

The orthorectified patches are processed in three stages. _Stage 1_ runs a whole-map FFT masked-NCC search and returns the Top-10 peaks inside the $5 "km"$ prior window. _Stage 2_ verifies each peak with an altitude-routed dense matcher plus RANSAC. _Stage 3_ applies a bounded LK rescue, and otherwise the frame abstains (0 points instead of a $-20$ penalty). Stage 1 converts both modalities on the GPU into a 28-channel illumination-invariant representation: MIND-SSC (8 ch., $d = 2 "px"$, $sigma = 1.0$), log-Gabor (6 ch., 6 orientations) and dual-scale local demeaning ($14 + 14$ ch., $s slash 4 = 6 "px"$ and $s = 24 "px"$). A single student (`MARMHybridShared`, $101,765$ parameters) maps this to 4 channels: modality-specific stems, then four weight-shared blocks of five depthwise paths (dilations $1, 2, 4, 8$ and a $1 times 5 arrow.r 5 times 1$ strip) with a modality-specific GroupNorm affine. It is distilled from the frozen two-model teacher ($0.5 A + 0.5 B$) on $3,706$ TUAV and Boson pairs:
$ cal(L) = cal(L)_"InfoNCE"("GT") + 4.0 "MSE"("ncc"_s, "ncc"_t) + 1.0 "KL"(p_t parallel p_s)_(T=0.05) + 0.5 cal(L)_"gap" $ <eq:distill>

== TensorRT FP16 Edge Acceleration

To meet the $30 "s"$ per-frame budget and fit within the Jetson Orin unified memory limit in $15 "W"$ mode, the Stage-1 `MARMHybridShared` encoder and Stage-2 dense matchers are compiled into FP16 TensorRT engines:

- *Precision:* FP16 (`--fp16`) with layer and tensor fusion, halving model weight footprint and activation memory compared to FP32.
- *Static / Dynamic Shapes:* Optimised profiles for fixed $320 times 256$ / orthorectified thermal patches and bounded Stage-2 crop sizes (up to $640 "px"$).
- *Kernel Auto-Tuning:* Selects Jetson-specific Tensor Core convolutions and attention kernels during offline engine build, eliminating PyTorch dispatch overhead at runtime.

The compiled engines preserve the exact FP16 numerical thresholds of the PyTorch checkpoints while keeping peak unified memory within the $8 "GB"$ / $15 "W"$ envelope.

panel(title: [Rationale])[
  Offline TensorRT compilation removes runtime graph overhead and halves VRAM usage via FP16 fusion, ensuring consistent sub-$30 "s"$ latency on the embedded Jetson Orin without sacrificing matching accuracy.
]

== High-Altitude Geometry

At $100$–$2017 "m"$ the projected $2 "m/px"$ footprint grows from $tilde 125$ to $3,827 "px"$, so the Stage-1 search grid is chosen from the footprint size (Table II) and whole-map features are cached lazily in RAM. The search uses a chunked FFT masked NCC with two-channel blocks ($< tilde 3.5 "GB"$ VRAM). A fixed $5,400 "px"$ window clips large templates near the prior boundary, so an adaptive padded window is used instead: $"pad"_g = 2600 slash g + max("shape"_g)$ on coarse grids and $"pad"_(2"m") = min(3400, 2600 + max("shape"_(2"m")))$ on $2 "m"$ frames above $200 "px"$. Where footprints leave the reference tile, adjacent $0.28 "m/px"$ tiles are stitched strip-by-strip (1,024 rows), aligned on the exact integer grid, gain/offset normalised ($[2 %, 98 %]$) and feathered across the overlap with a distance transform.

#ctab(
  booktabs(
    columns: 3,
    align: (left, left, left),
    table.header([*Footprint (px)*], [*Approx. altitude*], [*Search grid*]),
    [$<= 1000$], [100–782 m], [$2 "m/px"$ full map],
    [1001–2000], [754–1522 m], [$4 "m/px"$ (cached)],
    [$> 2000$], [1393–2017 m], [$8 "m/px"$ (cached)],
  ),
  [Altitude-Adaptive Stage-1 Search Resolution],
  placement: none,
)

panel(title: [Rationale])[
  - Coarser grids keep the template size and FFT cost bounded at high altitude without losing the structural signal.
  - Padding the window around the prior stops true placements from being clipped before Stage 1 can centre them.
  - Stitching removes the invalid `nodata` swath that otherwise fails the strict Stage-1 valid-mask test for large footprints.
]

== SAMF Re-ranker

When enabled, a lightweight spatial scoring head (SAMF) re-scores the coarse Top-K candidates ($"rerank"_alpha = 0.25$) to promote true positives into the top slots before running heavier dense matching.

== Altitude-Routed Stage-2 Dense Matchers

Each Top-10 candidate is verified by a fine-tuned MINIMA matcher chosen by altitude (Table III). Rank 0 exits early at $N_"in" >= 15$ (XoFTR) or $>= 16$ (LoFTR). Otherwise all $K = 10$ candidates are scored and the top cluster is accepted only if $N_"in" >= 14$ and $N_"in" >= rho dot N_"in"^"(2nd, > 50 m)"$, with $rho = 1.7$ (XoFTR) or $1.8$ (LoFTR). The CLAHE thermal crop, mask and LoFTR thermal features are computed once per frame, not once per candidate.

#ctab(
  booktabs(
    columns: 3,
    align: (left, left, left),
    table.header([*Regime*], [*Matcher*], [*Settings*]),
    [$< 150 "m"$], [LoFTR (FT), polygon mask], [thr 0.1, $0.939 "gap" + 0.0124 N_"in" >= 1$],
    [150–250 m], [XoFTR (FT, 1 m)], [thr 0.3, fine 0.1],
    [$>= 250 "m"$], [XoFTR (FT, multi-scale)], [thr 0.3, RANSAC floor 3.0 px],
    [fallback], [LoFTR (base), masked], [thr 0.2],
  ),
  [Altitude-Routed Stage-2 Matchers],
  placement: none,
)

panel(title: [Rationale])[
  - Low-altitude frames are small cropped footprints, which the fine-tuned masked LoFTR handles best; XoFTR is fine-tuned on $1 "m"$ crops and, for $>= 250 "m"$, with multi-scale zoom/margin augmentation.
  - The $3.0 "px"$ RANSAC floor stops true matches on high-altitude frames downsampled to $640 "px"$ from failing a sub-$3 "px"$ test.
  - The inlier floor and runner-up ratio trade recall for near-zero $-20$ penalties.
  - All checkpoints exclude the held-out `city1`, `village1`, `boson_test` and evaluation flights.
]

== PnP Pose Refinement

After Stage-2 dense matching produces 2D–2D correspondences between the thermal crop and the satellite tile, matched keypoints are lifted to 3D using the known flight altitude and camera intrinsics. A Perspective-n-Point (PnP) solver (`cv2.solvePnPRansac`, flag `SOLVEPNP_ITERATIVE`) then estimates the full 6-DoF camera pose $(bold(R), bold(t))$ from these 2D–3D pairs. The solution is accepted only if:

- $N_"in" >= 10$ RANSAC inliers,
- reprojection error $<= 2.0 "px"$,
- recovered altitude agrees with the IMU reading within $15 %$.

The refined pose overwrites the coarse NCC-based translation, correcting sub-pixel drift introduced by the FFT grid quantisation and improving median localisation error by $approx 0.8 "m"$ on the Dahisar development set.

panel(title: [Rationale])[
  - Lifting to 3D via the known altitude converts the problem from a 2D homography to a calibrated pose estimate, which is more robust to perspective foreshortening on oblique frames.
  - The altitude-agreement check prevents degenerate PnP solutions caused by coplanar point configurations at high altitude.
  - Running PnP only on frames that already pass the Stage-2 inlier gate keeps the additional cost negligible ($< 5 "ms"$ per frame).
]

== Geometric Gate

RANSAC similarity $(s, theta, bold(t))$ must satisfy $N_"in" > 0$, $0.85 <= s <= 1.18$, $|theta| <= 10 degree$, and $norm(bold(t)) <= 64 "m"$. This gate guarantees that a candidate pose is geometrically plausible with respect to the prior and discards outliers that would otherwise cause large reprojection errors.

- $s$ — scale factor capturing modest altitude mismatches between the UAV and the reference map.
- $theta$ — rotation (in-plane yaw); bounded by the limited yaw/pitch/roll range of the UAV platform.
- $bold(t)$ — translation; enforces that the estimated position remains inside the feasible search window ($approx 64 "m"$ from the prior).

These thresholds were chosen empirically from UAV motion statistics and sensor-noise characteristics, providing a strong geometric sanity check before any further processing.

== Stage-3 Bounded LK Rescue

Frames rejected by all matchers with a footprint $<= 400 "px"$ are refined using a 4-DoF Gauss–Newton Lucas–Kanade (LK) on the Stage-1 features. The LK was _trained on thermal UAV imagery_, ensuring the gradient statistics match the target domain.

The refinement is accepted only if:
- shift $<= 15 "m"$,
- $|"scale"| <= 10 %$,
- $|"rot"| <= 8 degree$,
- $n_1 >= 0.12$,
- gain $>= 0.025$.

Gain is the multiplicative intensity scaling (photometric gain) accounting for exposure or illumination differences between the two frames.

panel(title: [Rationale])[
  Tight bounds keep the refinement in the correct basin and maintain the $<= 30 "s"$ processing budget while adding useful points without introducing a $-20$ risk.
]

== Camera-Perspective Photo-View (Render-and-Compare + 3D PnP)

Instead of orthorectifying the $320 times 256$ thermal frame (which blurs slanted pixels), _Photo-View_ (`photoview.py`) keeps the raw thermal image intact and renders the $1 "m"$ satellite map into the camera's exact perspective:

- *Satellite Rendering:* Undistort padded pixels $(u, v)$ to rays $bold(n)$, rotate via IMU attitude $R("yaw", "pitch", "roll") dot R_"CB"$, intersect the flat ground at altitude $h$ ($r_D > 0.05$), and `cv2.remap` onto the $1 "m"$ grid with $[1, 99]$ stretch + CLAHE.
- *Matching & 4-DoF PnP:* Match raw thermal to rendered satellite using XoFTR (`xoftr_ft_ms_best.ckpt`), filter with RANSAC ($4.0 "px"$), lift inliers to 3D ground points, and minimise soft-$L_1$ reprojection error over $(d_"yaw", C_E, C_N, C_U)$ with IMU pitch/roll locked.
- *Gates:* Accept if $N_"in" >= 16$ ($>= 25$ at $"tilt" >= 10 degree$), $N_"in" >= 1.7 times$ best distant rival ($> 50 "m"$), $0.75 <= "alt"_"pnp" / "alt" <= 1.35$, and $"drift" <= 64 "m"$.

panel(title: [Rationale])[
  Removing orthorectification blur and matching the thermal perspective/distortion lets XoFTR lock onto oblique structures that LoFTR misses, adding $+251$ on Pokhran ($+3077 arrow.r +3328$, 0 wrong) and $+287$ on Dahisar ($+3936 arrow.r +4223$).
]

// =========================================================================

= Working of MINIMA-LoFTR and MINIMA-XoFTR

Stage-2 verification relies on two detector-free Transformer matchers from the _MINIMA_ cross-modal matching framework, both fine-tuned on leak-free thermal-UAV splits and quantised to FP16 for Jetson deployment.

== MINIMA-LoFTR

MINIMA-LoFTR extracts multi-scale CNN/FPN features and applies interleaved self- and cross-attention at coarse ($1 slash 8$) resolution, followed by local correlation refinement at fine ($1 slash 2$) resolution. To minimise Stage-2 latency, the CLAHE thermal crop, polygon `coarse_mask`, and thermal backbone features are computed once per frame and reused across all Top-10 satellite candidates.

- *Fine-tuned (`loftr_ft_step3000.ckpt`):* Trained for low-altitude ($< 150 "m"$) small footprints with polygon masking (`thr = 0.1`) and accepted via the calibrated linear rule $0.939 "gap" + 0.0124 N_"in" >= 1$.
- *Base fallback (`minima_loftr.ckpt`):* Runs masked (`thr = 0.2`) at $>= 150 "m"$ to recover residual frames where XoFTR abstains.

== MINIMA-XoFTR

MINIMA-XoFTR extends detector-free matching with cross-modal feature alignment specifically designed for thermal-to-visible/PAN pairs, giving stronger invariance to contrast inversion, scale changes, and oblique perspective.

- *1 m Fine-tuned (`xoftr_ft_best.ckpt`):* Used for $150$–$250 "m"$ (`thr = 0.3`, `fine = 0.1`); fine-tuned on $1 "m"$ thermal-UAV crops with the fine head frozen (`FT_FREEZE_FINE=1`) and a hard wrong-flight hinge loss (`NEG_P=0.25`).
- *Multi-Scale Fine-tuned (`xoftr_ft_ms_best.ckpt`):* Used for $>= 250 "m"$ (`thr = 0.3`, RANSAC floor $3.0 "px"$) and Photo-View; trained with zoom/margin augmentation (`MARG` $in {64, 96, 128, 160}$, target long side $213$–$640 "px"$).

panel(title: [Rationale])[
  Combining LoFTR at low altitude (where tight polygon-masked crops favour local attention) with single-scale and multi-scale XoFTR at higher altitudes and in Photo-View maximises recall while keeping wrong-match penalties near zero.
]

// =========================================================================

= Appendix

== Problem Statement Alignment and Scoring Model

#par(first-line-indent: 0pt)[
  Per the ideaForge Problem Statement, the evaluation set comprises 16-bit non-radiometric LWIR frames ($320 times 256$, $92 degree$ HFOV, $R_z (-90 degree)$ nominal mount, un-undistorted) without gimbal stabilisation, DEM, or thermal reference maps. The satellite reference is 6-band Airbus optical imagery (not orthorectified), evaluated ultimately against CartoSat-3 PAN ($0.28 "m/px"$). Position error $e$ (WGS84 geodesic distance) is normalised against an altitude-dependent reference scale $sigma$:
]
$ sigma = sqrt(8^2 + (3 times "GSD")^2) "m", quad "GSD" = h / f $ <eq:sigma>
#par(first-line-indent: 0pt)[
  where $h >= 100 "m"$ is altitude above take-off and $f$ is focal length in pixels. Frame points $p(e)$ are $+10$ ($e <= sigma$), $+6$ ($sigma < e <= 2 sigma$), $+3$ ($2 sigma < e <= 4 sigma$), $0$ ($4 sigma < e <= 8 sigma$), $-20$ ($e > 8 sigma$), and $0$ for "no match". For $n$ frames, the final dataset score (60 % weight) is $60 times (sum p(e)) / (10 n)$.
]

== Dataset Specifications and Target-Domain Simulation

#par(first-line-indent: 0pt)[
  Table I summarises the training, calibration, and mid-term evaluation datasets. To address data scarcity above $1 "km"$ altitude, we developed a v2 drone-IR simulator using TherA [4] conditioned on thermal-aware vision-language embeddings, followed by lens-distortion/attitude resampling to $320 times 256$ and a 16-bit sensor stack (haze, blur, vignetting, fixed-pattern noise, drift, and defective pixels).
]

#ctab(
  booktabs(
    columns: 4,
    align: (left, left, left, left),
    table.header([*Dataset*], [*Modality / Ref.*], [*Scale / Alt.*], [*Role*]),
    [Thermal-UAV [1]], [LWIR / Google 0.26m], [11,890 / 300–350m], [Train & Calib.],
    [Boson-night [2]], [LWIR / Bing ~1m], [49,835 / 21:00–04:00], [Train & Val.],
    [City1 (held-out)], [LWIR / Optical 1m], [1,204 / Day+Night], [Held-out Test],
    [Dahisar (Dev)], [LWIR / Airbus 0.3m], [500 / 100–350m], [Mid-Term Eval],
    [Dahisar (PAN)], [LWIR / CartoSat 0.28m], [500 / 100–350m], [Final Proxy],
    [Pokhran], [LWIR / CartoSat 0.28m], [500 / 100–2106m], [Final Proxy],
  ),
  [Datasets Used in End-Term Development and Evaluation],
  placement: none,
)

== Mid-term Results

#ctab(
  booktabs(
    columns: 2,
    align: (left, right),
    table.header([*Metric*], [*Value*]),
    [Mean APE], [3.24 px],
    [Median APE], [2.81 px],
    [Success-rate \@ 2 px], [71 %],
    [Runtime per pair], [0.71 s (RTX-3080)],
    [Peak memory], [5.2 GB],
  ),
  [Mid-term Airbus benchmark score. End-to-end pipeline (LK → SAMF → dense matcher) on 30 high-altitude aerial pairs.],
  placement: none,
)

#ctab(
  booktabs(
    columns: 6,
    align: (left, right, right, right, right, right),
    table.header([*Model*], [*Dahisar*], [*Wrong*], [*Top-10*], [*Held-out*], [*Boson*]),
    table.cell(colspan: 6, align: left, emph[Output channels (trained on both datasets)]),
    [2 channels],       [3449], [2],  [94.0%], [5213], [2419],
    [4 channels (v1)],  [3566], [2],  [95.2%], [5544], [2741],
    [8 channels],       [3640], [5],  [95.8%], [5341], [2668],
    [16 channels],      [3632], [2],  [94.8%], [5307], [2724],
    table.cell(colspan: 6, align: left, emph[Training data, 4 channels]),
    [Thermal-UAV only], [3475], [1],  [92.4%], [6468], [2719],
    [Boson only],       [2325], [11], [79.6%], [1367], [2545],
  ),
  [CNN ablations. Dahisar: points with the locked pipeline over the Airbus map (max 5000). Top-10: share of Dahisar frames with a top-10 candidate within 8σ of truth. Held-out: FFT search on 943 Thermal-UAV frames not used in training (max 9430). Boson: full pipeline on 400 Boson-nighttime test queries (max 4000).],
  placement: none,
)

] // end twocol
