# EDA notes (T3)
- Rows: 682 raw, 627 usable. Missing values: see eda_missing_values.csv.
- Class counts: {'leaf_spot': 162, 'healthy': 156, 'nutrient_stress': 156, 'rust': 153}
- Images per plant: min 1, median 4, max 4 -> multiple photos of the same leaf
  exist, so a RANDOM IMAGE-LEVEL SPLIT WOULD LEAK. Splits are made by `plant_id`.
- Plants photographed under more than one lighting: 15 -> leak guard needed for the lighting hold-out.
- Sharpness outliers (> Q3+3*IQR): 39 images (very sharp / high-texture backgrounds), kept.
- Time ordering: no capture timestamp column in the schema; if you add `capture_time`, split chronologically per plant.
- Target/feature leakage risks:
  * background and device are correlated with class in small data (e.g. `location_group` vs label) - check Fig 1 / cross-tab below;
  * lighting group is correlated with device (the 'warm' group is a different phone) - shift = device + colour cast together;
  * duplicates/near-duplicates across plants were removed in the manifest step.
## Class x location cross-tab
| label           |   field_a |   field_b |   lab |
|:----------------|----------:|----------:|------:|
| healthy         |        58 |        51 |    47 |
| leaf_spot       |        70 |        52 |    40 |
| nutrient_stress |        46 |        47 |    63 |
| rust            |        55 |        34 |    64 |
## Class x device cross-tab
| label           |   phonea |   phoneb |   phonec |
|:----------------|---------:|---------:|---------:|
| healthy         |       52 |       47 |       57 |
| leaf_spot       |       70 |       61 |       31 |
| nutrient_stress |       60 |       59 |       37 |
| rust            |       53 |       53 |       47 |
