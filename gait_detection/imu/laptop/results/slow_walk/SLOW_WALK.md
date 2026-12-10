# Slow walking: why the FSM misses heel strikes, and candidate fixes

Produced by `analysis/slow_walk_study.py`. Board FSM = `SAKER_Sender/GaitFsm.h` via `fsm_replay`, calibrated as in the published numbers (first 12 s of walk_normal). The baseline row reproduces the published FSM numbers.

SR1 thresholds: swingEnter 65, heelStrike -13 deg/s (swingPeak 217, pushOffPeak 128).

## 1. Every missed walk_slow heel strike (baseline)

| Set | Rec | t (s) | Swing peak | swingEnter | FSM path | HS dip (deg/s) | Wi-Fi gap (ms) | Cause |
|---|---|---|---|---|---|---|---|---|
| benchmark walk_slow | AL1 | 149.84 | 155 | 72 | SWING@-0.65 > TERMINAL_SWING@-0.54 > STANCE@-0.13 | -27.4 (thr -15.4) | 200 | premature MID_SWING (drop rule on toe-off bump) -> TERMINAL_SWING timeout |
| benchmark walk_slow | AL1 | 182.12 | 140 | 72 | SWING@-0.82 > TERMINAL_SWING@-0.74 > STANCE@-0.33 | -37.2 (thr -15.4) | 400 | premature MID_SWING (drop rule on toe-off bump) -> TERMINAL_SWING timeout |
| benchmark walk_slow | AL1 | 195.74 | 204 | 72 | SWING@-0.57 > TERMINAL_SWING@-0.49 > STANCE@-0.08 | -42.6 (thr -15.4) | 50 | premature MID_SWING (drop rule on toe-off bump) -> TERMINAL_SWING timeout |
| benchmark walk_slow | YL1 | 142.75 | 122 | 79 | SWING@-0.34 > TERMINAL_SWING@-0.17 > STANCE@+0.24 | -9.8 (thr -15.4) | 0 | shallow HS dip (never below heelStrike) -> TERMINAL_SWING timeout |
| benchmark walk_slow | YL1 | 158.49 | 228 | 79 | SWING@-0.44 > TERMINAL_SWING@-0.23 > STANCE@+0.16 | -8.3 (thr -15.4) | 210 | HS detected +160 ms (outside +-150 ms) |
| benchmark walk_slow | YL1 | 160.21 | 196 | 79 | SWING@-0.47 > TERMINAL_SWING@-0.28 > STANCE@+0.13 | -24.9 (thr -15.4) | 50 | HS dip came after the 400 ms TERMINAL_SWING timeout |
| benchmark walk_slow | YL1 | 163.64 | 235 | 79 | SWING@-0.47 > TERMINAL_SWING@-0.27 > STANCE@+0.14 | -13.6 (thr -15.4) | 100 | shallow HS dip (never below heelStrike) -> TERMINAL_SWING timeout |
| benchmark walk_slow | YL3 | 147.76 | 139 | 66 | SWING@-0.41 > TERMINAL_SWING@-0.09 > STANCE@+0.32 | -12.3 (thr -15.2) | 100 | shallow HS dip (never below heelStrike) -> TERMINAL_SWING timeout |
| SR1 slow walk | SR1 | 154.04 | 304 | 65 | SWING@-0.67 > TERMINAL_SWING@-0.42 > STANCE@-0.15 | -75.3 (thr -12.8) | 0 | HS detected -150 ms (outside +-150 ms) |

**Cause tally**

| Cause | Benchmark walk_slow | SR1 slow walk | Total |
|---|---|---|---|
| premature mid-swing | 3 | 0 | 3 |
| shallow HS dip | 3 | 0 | 3 |
| HS >150 ms late | 1 | 1 | 2 |
| dip after 400 ms timeout | 1 | 0 | 1 |

## 2. Slow vs normal strides

| Set | Task | Strides | Stride (s) | Swing peak | HS dip median | HS dip shallowest 10% | FSM TERMINAL_SWING median / p95 (ms) | FSM TS > 300 ms |
|---|---|---|---|---|---|---|---|---|
| benchmark | walk_normal | 330 | 1.24 | 282 | -79.5 | -59.7 | 90 / 180 | 1% |
| benchmark | walk_slow | 257 | 1.47 | 221 | -57.0 | -36.8 | 140 / 270 | 4% |
| SR1 | walk_normal | 45 | 1.48 | 252 | -71.4 | -62.8 | 140 / 190 | 0% |
| SR1 | walk_slow | 36 | 1.71 | 230 | -66.5 | -56.4 | 200 / 330 | 13% |

## 3. Candidates (HS recall within +-150 ms; false HS per 100 strides)

| Candidate | SR1 walk_slow | SR1 test set | SR1 false/100 | Benchmark walk_slow | Benchmark all | Bench false/100 | Bench median (ms) |
|---|---|---|---|---|---|---|---|
| baseline (published) | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 97.5% / 1.9 | 1376/1394 (98.7%) | 1.22 | -30.00000000002956 |
| swingEnter 0.25 | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 96.9% / 2.2 | 1375/1394 (98.6%) | 1.29 | -30.00000000002956 |
| swingEnter 0.20 | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 96.9% / 2.2 | 1377/1394 (98.8%) | 1.58 | -30.00000000002956 |
| calibrate on slow walk | 42/44 (95.5%) | 113/115 (98.3%) | 2.6 | 97.5% / 1.6 | 1381/1394 (99.1%) | 1.08 | -39.99999999996362 |
| minSwing 150 ms | 42/44 (95.5%) | 113/115 (98.3%) | 2.6 | 97.8% / 1.9 | 1380/1394 (99.0%) | 1.43 | -30.00000000002956 |
| midSwingDrop 0.6 | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 98.1% / 2.5 | 1380/1394 (99.0%) | 1.36 | -30.00000000002956 |
| maxTermSwing 500 ms | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 97.8% / 2.5 | 1379/1394 (98.9%) | 1.36 | -30.00000000002956 |
| maxTermSwing 600 ms | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 98.1% / 2.8 | 1382/1394 (99.1%) | 1.79 | -30.00000000002956 |
| maxTermSwing 800 ms | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 98.1% / 3.8 | 1383/1394 (99.2%) | 2.37 | -30.00000000002956 |
| maxTermSwing 0.35 x last stride | 43/44 (97.7%) | 114/115 (99.1%) | 1.7 | 97.8% / 2.2 | 1379/1394 (98.9%) | 1.29 | -30.00000000002956 |
| heelStrike 0.05 | 42/44 (95.5%) | 113/115 (98.3%) | 2.6 | 98.8% / 1.2 | 1383/1394 (99.2%) | 1.00 | -39.99999999999204 |
| heelStrike 0 (zero crossing) | 43/44 (97.7%) | 114/115 (99.1%) | 2.6 | 99.1% / 1.6 | 1384/1394 (99.3%) | 1.00 | -40.00000000000625 |
| heelStrike 0.05 + midSwingDrop 0.6 | 42/44 (95.5%) | 113/115 (98.3%) | 2.6 | 99.7% / 1.2 | 1387/1394 (99.5%) | 1.00 | -39.99999999999204 |
| heelStrike 0.05 + minSwing 150 ms | 41/44 (93.2%) | 112/115 (97.4%) | 3.5 | 99.1% / 1.2 | 1386/1394 (99.4%) | 1.22 | -39.99999999999204 |
| heelStrike 0.05 + maxTermSwing 600 ms | 42/44 (95.5%) | 113/115 (98.3%) | 2.6 | 99.7% / 1.2 | 1389/1394 (99.6%) | 1.29 | -39.99999999999204 |
| heelStrike 0.05 + maxTermSwing 500 ms | 42/44 (95.5%) | 113/115 (98.3%) | 2.6 | 99.7% / 1.2 | 1388/1394 (99.6%) | 1.15 | -39.99999999999204 |

Recommended in the report: **heelStrike 0.05 + maxTermSwing 500 ms**. Per task: `candidates_by_task.csv`.
