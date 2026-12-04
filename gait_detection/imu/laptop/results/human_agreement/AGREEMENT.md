# Inter-annotator agreement: human vs ground truth (annotator A)

**What was compared.** A human annotator re-marked 10 windows of 8 s each (80 s of walking) without seeing the ground truth. The ground truth is annotator A: AI agents working from the same plots, with partial human review. Both followed `annotations/ANNOTATION_GUIDE.md`. The windows come from 6 recordings: AL1 and AL2 (Amjad, in slippers, 3 windows) and YL1, YL2, YL3 and YR1 (Yousef, 7 windows). By pace there are 4 `walk_normal`, 4 `walk_slow` and 2 `walk_fast` windows. Only marks inside the 8 s were scored. The 1 s of context on each side was not scored, and neither were stretches A had marked unclear or still. That leaves 233 human marks and 237 A marks. Each human mark was paired with the nearest A mark of the same type, one to one. Phases were compared sample by sample at 100 Hz (7,227 samples).

**Headline numbers (raw).** "Matched" means the share of A's marks that the human also placed within the tolerance. Timing is human − A, taken over pairs within ±150 ms.

| event | marks (human / A) | matched ±50 ms | matched ±150 ms | median | mean | SD | 90th pct of the gap |
|---|---|---|---|---|---|---|---|
| HS | 59 / 59 | 51 (86 %) | 56 (95 %) | −10 ms | −1 ms | 28 ms | 50 ms |
| PO | 57 / 59 | 46 (78 %) | 56 (95 %) | −25 ms | −31 ms | 44 ms | 105 ms |
| TO | 56 / 58 | 56 (97 %) | 56 (97 %) | 0 ms | −6 ms | 13 ms | 25 ms |
| MS | 61 / 61 | 61 (100 %) | 61 (100 %) | 0 ms | +1 ms | 14 ms | 20 ms |

At ±150 ms, almost every human mark has an A partner: HS 95 %, PO 98 %, TO and MS 100 %. Agreement across the 4 phases is **93.4 %** (Cohen's κ = **0.911**). With STANCE and PRE_SWING merged, as in the benchmark's 3-phase score, it is **96.4 %**. κ by pace is 0.921 for normal, 0.924 for slow and 0.867 for fast. κ by person is 0.871 for Amjad and 0.929 for Yousef.

**What the disagreements are.** All 23 mark pairs that differ by more than 50 ms, or have no partner, were checked by eye on the plots:

| class | HS | PO | TO | MS |
|---|---|---|---|---|
| (a) human departs from the guide | 7 | 0 | 0 | 0 |
| (b) A departs from the guide | 0 | 0 | 0 | 0 |
| (c) genuinely ambiguous | 1 | 12 | 1 | 0 |
| (d) a mark missed or invented | 0 | 1 | 1 | 0 |

- **HS (a), 7 cases.** The guide puts HS at the start of the impact spike in |acc|. In these 7 cases the human marked the deeper shank dip that comes after the spike instead, 70–190 ms after A: 5 in Amjad's normal-pace windows (w01, w04) and 2 in YR1 at slow pace, where the impact spikes are small. The guide warns about exactly this trap. A followed the rule every time. In Amjad's fast window (w07), the human followed the rule as well.
- **PO (c), 11 cases.** In these strides, late stance does not end in a flat plateau but slopes gently down. The guide's PO wording then fits two points. The human took the top of the last bump, where the slope starts. A took the knee where the steep fall into TO begins. That is why the human's PO is systematically earlier, by 25 ms at the median. Six of these 11 are in AL2 at fast pace (w07), which is the main reason PO matches only 6 of 14 within ±50 ms at fast pace.
- **Other (c), 3 cases.** One HS, one PO and one TO sat in Wi-Fi gaps. A placed them as unsure. The human left them out, or for the HS used the guide's fallback for gaps. **(d), 2 cases:** in one slow stride (w02), the human skipped one TO and one PO that are clearly visible in the plots.

**If the human had followed the HS rule.** This repeats the comparison without the 7 class (a) HS pairs, and without the samples between the two marks of each pair. HS then matches 51 of 52 within ±50 ms (98 %) and 52 of 52 within ±150 ms (100 %), with a median of −10 ms and SD 18 ms. Phase agreement rises to 94.5 % (κ = 0.926), or 97.5 % with STANCE and PRE_SWING merged. The other event types do not change.

**What this means for the benchmark's ground truth.** The benchmark counts a detection as found within ±150 ms of a ground-truth mark.
- **HS, TO and MS.** Two independent annotators agree to within 10 ms at the median, with SD 13–18 ms once the HS rule is followed. 90 % of pairs are within 50 ms or less. The ±150 ms window is therefore much wider than the uncertainty in the labels, so a detector's HS, TO and MS scores reflect the detector, not label noise. Timing errors of a few tens of ms against these marks are at the limit of what the labels can resolve.
- **PO.** PO is the soft landmark. The spread (SD 44 ms, 90th percentile 105 ms) uses a large part of the ±150 ms window, and 3 of 59 A marks fell outside it. PO timing and the 4-phase PRE_SWING scores therefore carry roughly ±40 ms of label uncertainty, and gaps of that size should not be read as detector error. The 3-phase score avoids this problem: there the annotators agree on 96–97 % of samples.
- **No class (b) case was found**, so where the two annotators differ, A's marks were consistent with the guide.

Limits: this is one human annotator over 80 s. Fast walking (2 windows) and Amjad (3 windows) have few samples, and only gaps larger than 50 ms were inspected by eye.

*Files: `per_window.csv`, `per_event.csv`, `pace_breakdown.csv`, `person_breakdown.csv`, `confusion.csv`, `disagreements.csv` (with the by-eye class and a note for each), `disagreement_classes.csv` (the class input) and `summary.json`. Produced by `analysis/human_agreement.py ../annotations/human_agreement/portal_db/human --all`.*
