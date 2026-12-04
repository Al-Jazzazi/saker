# Inter-annotator agreement: fuller statistics

Human second annotator vs annotator A, same 10 windows (8 s each, 100 Hz) and scoring as `AGREEMENT.md`. **Raw** = all scored samples and marks; **excl. (a)** = the 7 HS pairs where the human broke the guide's HS rule are left out.

**Statistics used.** *Cohen's κ* corrects percent agreement for agreement expected by chance. κ is depressed when class prevalences are unequal (the kappa paradox), so we also report *PABAK* (prevalence- and bias-adjusted κ) and *Gwet's AC1*, which are robust to it. *Krippendorff's α* (nominal) is the standard reliability measure across fields. Here the four phases cover 16%–35% of samples, so all four coefficients come out close together. For continuous gait parameters we use *ICC* (Shrout & Fleiss; ICC(2,1) = two-way random, absolute agreement, so a systematic offset between annotators lowers it; ICC(3,1) = consistency, which ignores such an offset) and *Bland–Altman* bias with 95 % limits of agreement (LoA = bias ± 1.96 SD). The 95 % CIs come from a cluster bootstrap that resamples whole windows (2000 draws, seed 0), because samples within a window are autocorrelated. With only 10 clusters the CIs are approximate and probably somewhat narrow. Bands: Landis & Koch for κ (<0 poor, 0–0.20 slight, 0.21–0.40 fair, 0.41–0.60 moderate, 0.61–0.80 substantial, 0.81–1.00 almost perfect). Koo & Li 2016 for ICC (<0.5 poor, 0.5–0.75 moderate, 0.75–0.9 good, >0.9 excellent).

**Per-sample phase agreement** (95 % CI)

| variant | phases | agree | Cohen's κ | PABAK | Gwet's AC1 | Krippendorff's α |
|---|---|---|---|---|---|---|
| raw | 4 | 93.4% | 0.911 (0.876–0.936) | 0.913 (0.879–0.937) | 0.913 (0.880–0.937) | 0.911 (0.876–0.936) |
| raw | 3 | 96.4% | 0.938 (0.913–0.958) | 0.946 (0.923–0.964) | 0.950 (0.928–0.966) | 0.938 (0.913–0.958) |
| excl. (a) | 4 | 94.5% | 0.926 (0.892–0.946) | 0.927 (0.894–0.948) | 0.928 (0.895–0.948) | 0.926 (0.892–0.946) |
| excl. (a) | 3 | 97.5% | 0.957 (0.947–0.965) | 0.963 (0.954–0.970) | 0.965 (0.957–0.972) | 0.957 (0.947–0.965) |

Per phase (raw, one-vs-rest, human against A): STANCE κ 0.888, F1 0.926; PRE_SWING κ 0.896, F1 0.920; SWING κ 0.960, F1 0.971; TERMINAL_SWING κ 0.899, F1 0.916.

**Event timing** (human − A, pairs within ±150 ms; raw)

| event | pairs | bias (ms) | 95 % LoA (ms) | ≤10 ms | ≤20 ms | ≤50 ms | F1 ±50 | F1 ±150 |
|---|---|---|---|---|---|---|---|---|
| HS | 56 | -1 | -56 to +54 | 62% | 80% | 91% | 0.864 | 0.949 |
| PO | 56 | -31 | -117 to +55 | 39% | 50% | 82% | 0.793 | 0.966 |
| TO | 56 | -6 | -33 to +21 | 71% | 89% | 100% | 0.982 | 0.982 |
| MS | 61 | +1 | -25 to +28 | 72% | 95% | 100% | 1.000 | 1.000 |
| all | 229 | -9 | -68 to +50 | 62% | 79% | 93% | 0.911 | 0.974 |

Excl. (a): HS bias -7 ms, LoA -42 to +28 ms, F1 ±50 0.981, ±150 1.000; other events unchanged.

**Gait parameters per stride** (raw, n = 38 strides in 10 windows; CIs by window bootstrap)

| parameter | mean A | ICC(2,1) (95 % CI) | ICC(3,1) | bias | 95 % LoA | mean abs diff |
|---|---|---|---|---|---|---|
| stride time (ms) | 1279 | 0.97 (0.91–0.99) excellent | 0.97 | +0.3 | -72 to +72 | 24.5 |
| stance time (ms) | 751 | 0.95 (0.86–0.98) excellent | 0.96 | -8.4 | -71 to +55 | 23.2 |
| swing time (ms) | 528 | 0.92 (0.83–0.95) excellent | 0.92 | +8.7 | -49 to +67 | 21.3 |
| stance pct (%) | 59 | 0.87 (0.72–0.94) good | 0.88 | -0.6 | -4 to +3 | 1.6 |
| STANCE (ms) | 457 | 0.75 (0.40–0.92) good | 0.83 | -40.5 | -139 to +58 | 48.4 |
| PRE SWING (ms) | 294 | 0.66 (0.44–0.88) moderate | 0.72 | +32.1 | -74 to +138 | 42.1 |
| SWING (ms) | 334 | 0.91 (0.78–0.94) excellent | 0.93 | +8.7 | -28 to +45 | 15.5 |
| TERMINAL SWING (ms) | 193 | 0.88 (0.79–0.93) good | 0.88 | +0.0 | -62 to +62 | 21.6 |

Excl. (a) (n = 33 strides): ICC(2,1) stride time 0.99, stance 0.98, swing 0.95, stance % 0.91, PRE_SWING 0.65.

**By pace and person** (raw, 4-phase): walk_fast (2 win) κ 0.867, AC1 0.871; walk_normal (4 win) κ 0.921, AC1 0.924; walk_slow (4 win) κ 0.924, AC1 0.926; Amjad (3 win) κ 0.871, AC1 0.876; Yousef (7 win) κ 0.929, AC1 0.931.

**Interpretation.** Per-sample phase agreement is almost perfect on every coefficient (4-phase κ 0.911, AC1 0.913, α 0.911; 3-phase κ 0.938), with all lower 95 % bounds at or above 0.87, so the choice of coefficient does not change the conclusion. For HS, TO and MS the limits of agreement stay within ±56 ms, well inside the benchmark's ±150 ms matching window, so annotator disagreement alone should rarely push a correct detection outside it; PO is the exception (bias -31 ms, the human marking earlier; LoA -117 to +55 ms, most of the way to the edge). That PO offset is why the PO-bounded phase durations agree least (STANCE ICC(2,1) 0.75, PRE_SWING 0.66, each below its ICC(3,1)). Stride, stance and swing time reach ICC(2,1) 0.97, 0.95 and 0.92 (lowest band: excellent), helped by the wide spread of paces; the per-stride LoA (stride time -72 to +72 ms) are the better guide to how far one stride's value can differ between annotators.

**Limits.** 10 windows (80 s), 2 annotators, one human; annotator A is AI agents with partial human review, so this is agreement with the reference, not with an independent expert panel. Fast pace and Amjad have 2–3 windows each, so their breakdowns are indicative only. The bootstrap has only 10 clusters. Event timing is measured on a 10 ms grid.

*Produced by `analysis/agreement_stats.py ../annotations/human_agreement/portal_db/human --all`; full numbers in `agreement_stats.json` and the four `*_stats.csv` / `gait_parameter_icc.csv` files.*
