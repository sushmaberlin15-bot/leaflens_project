# Manifest report (FR-01)

- raw rows: 682
- usable rows: 627
- excluded: 55

## Exclusion reasons

| exclude_reason     |   count |
|:-------------------|--------:|
| label_disagreement |      23 |
| blurry             |      15 |
| duplicate          |      12 |
| missing_license    |       3 |
| too_dark           |       2 |

- duplicates found: 12 (exact 6, near 6); cross-plant duplicates (leak risk, removed): 0
- blurry flagged: 15; too dark: 5; cluttered background (warning only): 60
- label disagreement (annotator 1 vs 2): 24; model-suspect labels (kept, flagged): 95

## Usable images per class x lighting

| label           |   daylight |   shade |   warm |
|:----------------|-----------:|--------:|-------:|
| healthy         |         63 |      36 |     57 |
| leaf_spot       |         84 |      47 |     31 |
| nutrient_stress |         77 |      42 |     37 |
| rust            |         44 |      62 |     47 |

Minimum images per class: 153 (SRS target: 150+ where feasible)