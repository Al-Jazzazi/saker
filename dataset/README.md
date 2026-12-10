# SAKER gait dataset

Shank and thigh IMU recordings of healthy walking, with every stride annotated (heel strike, push-off, toe-off, mid-swing). It is the data behind the gait-detection results in the SAKER capstone final report (NYU Abu Dhabi, Fall 2026), where the knee exoskeleton's on-board state machine (FSM) and several ML models are scored against these labels.

- 8 recordings, 3 participants, about 54 minutes, 100 Hz.
- 8,082 annotated gait events (7,186 in the 7 benchmark recordings, 896 in the new-person recording SR1), with per-mark *unsure* flags and spans for standing still, irregular walking and unclear signal.
- Per-sample phase labels exactly as the benchmark used them.
- A blind human cross-annotation of 10 windows (237 marks).

```
dataset/
  README.md              this file
  ANNOTATION_GUIDE.md    the guide every mark followed (examples/ holds its worked examples)
  recordings.csv         one row per recording: participant, leg, footwear, duration, gaps, calibration, counts
  raw/<ID>.csv           raw IMU logs (byte-identical copies of the logged files, renamed)
  labels/<ID>_events.csv annotated events
  labels/<ID>_spans.csv  still / irregular / unclear / gap / excluded spans
  labels/<ID>_phases.csv per-sample phase labels on the 100 Hz grid
  labels/chunks.csv      annotation chunks: who made the first pass, whether it was reviewed
  tasks/task_segments.csv  the scripted tasks (stand, walk_normal, ...) with times
  human_agreement/       blind human cross-annotation (windows, marks)
  export_dataset.py      regenerates everything here except this README from the repo, and prints the counts
```

## Sensors and placement

Two MPU6050 IMUs on the front of one leg, measured from the suprapatellar dip (the hollow just above the kneecap): the **thigh** IMU 10 cm above it and the **shank** IMU 10 cm below it, both on one I²C bus to an ESP32 on a hip belt. The ESP32 samples both at 100 Hz (MPU6050 low-pass 44 Hz, gyro ±500 deg/s, accelerometer ±4 g) and streamed every sample over Wi-Fi (UDP) to a laptop logger. Straps were put on by hand, so the sensor axes differ between sessions; nothing assumes a fixed orientation.

The sagittal (flexion/extension) rates used for annotation and by every method are derived in `gait_detection/imu/laptop/analysis/saker_data.py`:

- **Gyro bias**: the mean of the first 300 samples (3 s) of the opening stand, per axis (the board's still calibration had not been applied to the logged values).
- **Shank sagittal rate**: one gyro axis and sign, chosen by the board's own WALK calibration (`analyseWalk`, compiled from the firmware) on the first 12 s of `walk_normal`; signed so the shank's forward swing is positive. The result is in `recordings.csv` (`shank_axis`, e.g. `X-`).
- **Thigh sagittal rate**: the bias-removed thigh gyro projected on its main rotation direction in the same 12 s (the thigh board sits rotated, so no single axis fits), signed to move with the shank. The unit vector is in `recordings.csv` (`thigh_dir_x/y/z`).
- **Impact signal**: shank acceleration magnitude minus 1 g.

## Recordings

| ID | Participant | Leg | Footwear | Duration (s) | Missing samples | Tasks |
|---|---|---|---|---|---|---|
| YR1 | Participant 1 | right | sneakers | 316 (partial) | 10.4% | stand, walk_normal, stand, walk_slow, walk_fast |
| YR2 | Participant 1 | right | sneakers | 450 | 9.2% | full script |
| YL1 | Participant 1 | left | sneakers | 209 (partial) | 5.4% | stand, walk_normal, stand, walk_slow |
| YL2 | Participant 1 | left | sneakers | 450 | 6.7% | full script |
| YL3 | Participant 1 | left | sneakers | 450 | 6.4% | full script |
| AL1 | Participant 2 | left | slippers | 450 | 10.6% | full script |
| AL2 | Participant 2 | left | slippers | 450 | 6.9% | full script |
| SR1 | Participant 3 | right | not recorded | 450 | 5.3% | full script |

Full script: stand, walk_normal (about 120 s), stand, walk_slow, walk_fast, turns, stop_go, stand. YR1 and YL1 stopped early. Participants 1 and 2 are healthy team members. YR1–AL2 are the 7 benchmark recordings (Participants 1 and 2); SR1 is the new-person check (Participant 3, never used for training or tuning). The IMUs were on the leg named in the table; in the exoskeleton this is the healthy leg.

**SR1 sensor refit.** During SR1's `walk_fast` the IMUs were handled and refitted (from about 260.4 s) and the sender restarted: its `t_ms` and `seq` start again from zero at row 25,590, and no samples exist for 2.36 s (267.99–270.35 s). The task timing of the session page (every task within 10 ms of its schedule) gives the 2.36 s; `saker_data.board_ms` joins the two halves with it, and all times in the label files use the joined clock. After the refit the shank sensor sits reversed on the leg (its gravity direction changes and its sagittal rate turns anti-correlated with the thigh), so the shank sagittal rate derived as described above comes out with the opposite sign. The marks from 270.4 s on were placed on the mirrored landmarks and are kept here, but the new-person evaluation does not score anything from 260.4 s to the end (`excluded` span).

## `recordings.csv`

| column | meaning |
|---|---|
| `recording` | recording ID |
| `participant`, `leg`, `footwear` | as in the table above |
| `date` | recording date (YYYYMMDD) |
| `partial` | 1 if the script was stopped early |
| `duration_s` | time of the last sample, s |
| `received_samples` | samples kept by `saker_data.load` (rows in the raw CSV minus clock-jitter duplicates) |
| `grid_samples` | slots on the 100 Hz grid from the first to the last sample (rows in `<ID>_phases.csv`) |
| `missing_pct` | share of grid slots with no sample (Wi-Fi gaps), % |
| `tasks` | task order, from the `task` column |
| `walk_normal_start_s` | start of the first `walk_normal` segment |
| `cal_end_s` | end of the FSM's WALK calibration window (`walk_normal` start + 12 s) |
| `test_start_s` | start of the test set (`walk_normal` start + 30 s); see the test-set rule below |
| `shank_axis` | shank gyro axis and sign used as the shank sagittal rate (e.g. `X-`) |
| `thigh_dir_x/y/z` | unit vector the bias-removed thigh gyro is projected on to get the thigh sagittal rate |
| `fsm_swingEnter`, `fsm_pushOffEnter`, `fsm_heelStrike` | FSM thresholds (deg/s on the shank sagittal rate) from the board's WALK calibration on the calibration window |
| `n_HS` … `n_MS` | number of annotated events of each type |
| `unsure_HS` … `unsure_MS` | how many of them are flagged `unsure` |

## Raw files (`raw/<ID>.csv`)

One row per received sample, as logged.

| column | meaning |
|---|---|
| `t_ms` | board clock (ms since boot) when the sample was taken |
| `seq` | board sample counter; a jump of more than 1 means samples were lost on the Wi-Fi link |
| `mode` | board mode; `STANDBY` throughout (the FSM was not running while logging) |
| `phase`, `event` | FSM output; empty in these recordings |
| `assist` | motor command flag; 0 throughout |
| `thigh_ax`, `thigh_ay`, `thigh_az` | thigh acceleration, g, sensor axes |
| `thigh_gx`, `thigh_gy`, `thigh_gz` | thigh angular rate, deg/s, sensor axes, bias not removed |
| `shank_ax` … `shank_gz` | the same for the shank |
| `thigh_sag`, `shank_sag` | board's sagittal rates; empty (the board had not run its WALK calibration) |
| `task` | the scripted task being performed |

**Time base.** All label files use `time_s = (t_ms - first t_ms) / 1000`, seconds from the first sample of the recording (SR1: with the restart joined, see above). `grid_index = round(time_s × 100)` is the sample's slot on a regular 100 Hz grid; the rare sample that lands on an already-used slot (clock jitter) is dropped by `saker_data.load`, so `recordings.csv` `received_samples` can be a few fewer than the rows in the CSV.

**Wi-Fi gaps.** 5–11% of samples are missing in every recording (UDP loss over a phone hotspot). This affects **logging only**: the board itself sees every sample, so a detector running on the board never sees a gap. Gaps are listed as `gap` spans; the methods run on a grid where gaps are filled by straight lines, and filled samples (`received = 0`) are never scored.

## Labels

### `labels/<ID>_events.csv`

| column | meaning |
|---|---|
| `time_s` | event time, s (marks were placed to 0.01 s) |
| `grid_index` | `round(time_s × 100)`, the row in `<ID>_phases.csv` |
| `event` | `HS` heel strike, `PO` push-off, `TO` toe-off, `MS` mid-swing |
| `unsure` | 1 if the annotator could be more than ~40 ms off or was not sure the landmark is real |
| `source` | `first_pass` or `reviewed` (the chunk was independently re-checked and the reviewed file was used) |
| `chunk` | the ~1 min annotation chunk the mark came from (see `labels/chunks.csv`) |

A landmark marked from both sides of a chunk edge (same type, less than 80 ms apart) is kept once, at the mean time; this joined 2 pairs in the benchmark recordings (7,188 marks before joining, 7,186 after).

### `labels/<ID>_spans.csv`

`start_s`, `end_s`, `kind`. Spans of different kinds can overlap.

| kind | meaning |
|---|---|
| `still` | the leg is standing still; labelled STANCE |
| `irregular` | turning, pivoting, shuffling or tiny steps; visible marks inside are still annotated (often `unsure`). Informational only: it does not change labels or scoring |
| `unclear` | the annotator could not tell what the leg was doing, or a gap hid a mark; everything inside is unlabelled and not scored |
| `gap` | Wi-Fi gap: from the last received sample before it to the first after it |
| `excluded` | SR1 only: the stretch after the sensor refit, which the SR1 evaluation (`stranger_validation.py`) leaves out (not scored) |

### `labels/<ID>_phases.csv`

One row per 100 Hz grid slot from the first to the last sample: `grid_index`, `time_s`, `received` (1 = a real sample, 0 = inside a gap), `task`, `phase`.

`phase`: 0 STANCE, 1 PRE_SWING, 2 SWING, 3 TERMINAL_SWING, −1 unlabelled. Built by `labels.phase_labels`, the function the benchmark scores against: each mark starts a phase that runs to the next mark (HS→STANCE, PO→PRE_SWING, TO→SWING, MS→TERMINAL_SWING) if the next mark is the expected one in the cycle HS→PO→TO→MS→HS and the interval is believable (at most 2.5, 1.0, 1.0, 1.2 s from HS, PO, TO, MS; a longer HS→PO is allowed across a still span). Still spans are STANCE; unclear spans are −1; anything out of order is −1. SR1 `excluded` spans are *not* applied here (the SR1 evaluation applies them at scoring time).

### `labels/chunks.csv`

The 58 annotation chunks: `chunk`, `recording`, `start_s`, `end_s`, `first_pass` (`opus` or `sonnet`, see below), `reviewed` (1 = the reviewed file was used: 4 benchmark chunks and all 8 SR1 chunks).

### `tasks/task_segments.csv`

`recording`, `task`, `start_s`, `end_s` (times of the first and last sample of each task segment, from the `task` column). Tasks: `stand`, `walk_normal`, `walk_slow`, `walk_fast`, `turns`, `stop_go`. Every walking task includes turnarounds.

## How the annotations were made

The full protocol is in [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md). In short:

- There was no force plate or motion capture. Every stride was annotated **by eye** on plots of the shank sagittal rate, the thigh sagittal rate and the shank acceleration magnitude, one-minute chunk at a time, in 5 s windows plus 3 s zooms with a 20 ms grid. The plotting tool (`annot_tool.py`) only draws; it never suggests a mark, so the labels are independent of every detector.
- HS = onset of the first sharp impact spike after the swing peak; PO = end of the late-stance plateau where the shank starts its continuous fall into the toe-off dip; TO = bottom of that dip; MS = top of the swing peak.
- `unsure` marks (possibly more than 40 ms off) are kept in the files but are not scored as ground truth: detections near them are ignored. `unclear` spans are not scored at all.
- **Who annotated.** The first pass was made by AI vision models (Anthropic Claude Opus for 36 benchmark chunks, Claude Sonnet for 14), working only from the plot images under the same guide a human would use; SR1's 8 chunks were first marked by Claude Opus. A full re-check of one chunk moved none of its 155 marks by more than 15 ms, and 4 benchmark chunks and all SR1 chunks were independently reviewed (`source = reviewed`).
- **Human check.** A team member independently labelled 10 blind 8 s windows from 6 of the 7 benchmark recordings without seeing the existing marks (`human_agreement/`). Per-sample phase agreement with these labels was 93.4% (Cohen's κ = 0.911, 95% CI 0.876–0.936). For HS, TO and MS the 95% limits of agreement stay within ±56 ms; push-off carries about 40–90 ms of label uncertainty and is the least reliable landmark (62% of its marks are `unsure`, against 15–18% for the other events). The check covers one human and 10 windows.

### `human_agreement/`

- `windows.csv`: `window`, `recording`, `pace`, `start_s`, `end_s`, `completed`. 12 windows were drawn; 10 were completed (w10 and w11 were not).
- `human_marks.csv`: `window`, `time_s`, `event`, `unsure`. The human saw 1 s of context either side of each 8 s window, so some marks fall just outside it; only the 8 s window is compared (237 marks inside).
- `human_unclear.csv`: unclear spans the human marked (none).

The comparison (`human_agreement.py`, `agreement_stats.py`) and its outputs are in the repo under `gait_detection/imu/laptop/analysis/` and `results/human_agreement/`.

## Test-set rule

In every recording the opening stand and the **first 30 s of `walk_normal`** are reserved: the FSM calibrates on the first 12 s of `walk_normal` and online-learning methods fine-tune on up to the first 30 s. Everything from `walk_normal` start + 30 s (`test_start_s` in `recordings.csv`) to the end is the test set for every method. Across the 7 benchmark recordings this gives 212,435 labelled received samples and 1,394 sure heel strikes. SR1 follows the same script; its test set ends at the sensor refit (260.4 s).

## Counts

| | HS | PO | TO | MS | total | unsure (HS/PO/TO/MS) |
|---|---|---|---|---|---|---|
| YR1 | 181 | 183 | 182 | 181 | 727 | 17 / 51 / 19 / 14% |
| YR2 | 284 | 270 | 275 | 282 | 1,111 | 18 / 74 / 28 / 17% |
| YL1 | 137 | 136 | 137 | 134 | 544 | 13 / 77 / 16 / 12% |
| YL2 | 306 | 297 | 300 | 308 | 1,211 | 18 / 70 / 17 / 15% |
| YL3 | 318 | 311 | 315 | 313 | 1,257 | 17 / 41 / 14 / 13% |
| AL1 | 277 | 277 | 279 | 277 | 1,110 | 17 / 68 / 19 / 18% |
| AL2 | 310 | 302 | 306 | 308 | 1,226 | 16 / 60 / 13 / 18% |
| **benchmark** | **1,813** | **1,776** | **1,794** | **1,803** | **7,186** | **17 / 62 / 18 / 16%** |
| SR1 | 231 | 218 | 225 | 222 | 896 | 15 / 89 / 19 / 28% |

## Reproducing the report numbers

The analysis code reads the same files from `gait_detection/imu/laptop/data/` and `gait_detection/imu/laptop/annotations/` (each `raw/<ID>.csv` here is a byte-identical copy). Python with numpy, scipy, scikit-learn and matplotlib:

```sh
cd gait_detection/imu/laptop/analysis
./run_all.sh python3                    # merge marks, FSM vs ML benchmark -> ../results/benchmark/REPORT.md
python3 stranger_validation.py run      # new-person check (SR1)
python3 stranger_validation.py score    #   -> ../results/stranger/STRANGER.md
python3 human_agreement.py ../annotations/human_agreement/portal_db/human   # -> ../results/human_agreement/
cd ../../../..
python3 dataset/export_dataset.py       # rebuilds this folder (except README.md) and prints the counts above
```

## Licence and citation

The data and labels are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite:

> SAKER: Step-to Assist Knee Exoskeleton Robot. Senior Design Capstone final report (ENGR-UH 4011), Division of Engineering, NYU Abu Dhabi, Fall 2026. Dataset: https://github.com/Al-Jazzazi/saker/tree/master/dataset
