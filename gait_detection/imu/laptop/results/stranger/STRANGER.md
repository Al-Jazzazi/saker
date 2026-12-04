# New-person check: SR1 (`data/stranger_data.csv`)

Status: **preliminary single-subject check**. The source of the file has not been confirmed, so this is not yet a new-person validation (see Data integrity).

## Setup
- **Subject and data:** one person who is not in the benchmark; one recording of about 446 s, right leg, sneakers.
- **Protocol:** stand, slow walk, normal walk, turns, fast walk, stop-go, stand.
- **Ground truth:** marked by eye. Each of the 8 chunks was annotated and then reviewed. Totals: 294 HS, 268 PO, 284 TO, 291 MS (`annotations/merged/SR1_marks.json`).
- **FSM:** calibrated on the first 12 s of walking with `walk_cal`. Resulting thresholds: swingEnter 67, pushOffEnter -95, heelStrike -16.
- **ML:** every model was trained only on the 7 benchmark recordings.
  - *Tuned:* settings (debounce, MLP size) picked on AL1.
  - *Fixed:* debounce 2, MLP 32-16.
  - *Gate:* a heel strike counts only once per stride.
- **Online learning:** fine-tuned on the first 12 or 30 s, using either hand labels or FSM labels.
- **Test set:** from walk_normal start + 30 s; 298 s scored, 193 sure heel strikes.
- **Slow walk:** the slow walk before walk_normal (65 s, 42 HS) is scored separately.
- **Scoring:** the same rules as the benchmark (±150 ms event window; unclear spans ignored).

## Results (whole test set)
| Method | Macro F1 | HS recall | False HS /100 strides | HS offset |
|---|---|---|---|---|
| FSM | 0.46 | 0.73 | 11.9 | -30 ms |
| ML (tuned) | 0.76 | 0.99 | 191 | +10 ms |
| ML + gate (tuned) | 0.72 | 0.97 | 53 | 0 ms |
| ML (fixed) | 0.75 | 0.90 | 82 | +10 ms |
| ML + gate (fixed) | 0.73 | 0.90 | 46 | +10 ms |
| Online, hand labels, 30 s (tuned) | 0.72 | 0.97 | 178 | 0 ms |
| Online, FSM labels, 30 s (tuned) | 0.50 | 0.88 | 115 | -30 ms |

The benchmark's new-person result (LOPO) for comparison:

| Method | Macro F1 | HS recall | False HS /100 strides |
|---|---|---|---|
| ML | 0.87 | 0.98 | 32 |
| FSM | 0.59 | 0.99 | 1.2 |

## By task
| Task | FSM: F1 / HS recall / false HS | ML (tuned): F1 / HS recall / false HS |
|---|---|---|
| Normal walk | 0.58 / 0.99 / 0 | 0.94 / 1.00 / 16 (8 with gate) |
| Turns | 0.61 / 1.00 / 0 | 0.93 / 1.00 / 6 |
| Stop-go | 0.56 / 1.00 / 5 | 0.93 / 1.00 / 20 |
| Fast walk | 0.05 / 0.00 / 42 | 0.11 / 0.96 / 671 |
| Slow walk before setup | 0.60 / 0.88 / 0 | 0.92 / 1.00 / 40 (12 with gate) |

On the slow walk, the shank-only MLP with fixed settings scores F1 0.90 with 7 false HS per 100 strides.

On normal walking, turns and stop-go, both methods transfer to the new person at about the level they reach in the benchmark. ML phase F1 is 0.93–0.94, and both methods find every heel strike.

**Fast walk fails for every method.** In that segment alone, the shank angular velocity is sign-inverted: its 2nd/98th percentiles are -319/+158 deg/s, against -176/+251 in every other task. Almost all of the drop in the whole-test-set numbers comes from this segment. This is a data problem, not a detector problem.

**Online learning does not help here.** Fine-tuning on FSM labels makes things worse, because it learns the FSM's late push-off and toe-off.

## Data integrity
- **Copied stretches:** three stretches are exact sample-for-sample copies of earlier data:
  - 9.55–18.6 s (copy of 0–9.05 s)
  - 209.85–212.31 s (copy of 97.0–99.46 s)
  - 434.94–443.9 s (copy of 425.24–434.2 s)

  These are excluded from scoring (`EXCLUDE` in `analysis/stranger_validation.py`).
- **Fast walk:** the sign flip in the fast-walk segment is further evidence that the file was assembled from pieces.
- **Next step:** until the source is confirmed, report only the by-task results (normal, turns, stop-go, slow) as a preliminary check, and treat fast walk as invalid data.

## Reproduce
```
python analysis/labels.py merge
python analysis/stranger_validation.py run
python analysis/stranger_validation.py score   # -> results/stranger/
```
