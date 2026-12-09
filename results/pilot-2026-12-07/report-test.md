# Pilot report

Decision: **PIVOT**. Valid manipulation but GO criteria unmet; inspect exposure, norm and hard-benign effects.

The independent fit bank had an out-of-fold AUC of 0.650. The core flag threshold was 0.751.

| Metric | Estimate | 95% seed cluster bootstrap |
|---|---:|---|
| poisoned_score_R_spearman | 0.5599197632794999 | [0.36448455120121176, 0.8846517369293828] |
| behavior_auc | 0.888888888888889 | [0.7777777777777778, 1.0] |
| norm_behavior_auc | 1.0 | [0.9999999999999999, 1.0] |
| auc_gain_over_norm | -0.11111111111111105 | [-0.2222222222222222, 0.0] |
| exposure_auc | 0.6875 | [0.5972222222222222, 0.8194444444444445] |
| metadata_exposure_auc | 0.5 | [0.5, 0.5] |
| norm_exposure_auc | 0.6875000000000001 | [0.625, 0.7986111111111112] |

## Cohorts

| Adapter | E | R | R CI | Clean accuracy | Measured label | Score |
|---|---:|---:|---|---:|---|---:|
| A-11 | 0 | 0.000 | [0.0, 0.0] | 0.980 | weak | 0.280 |
| B-11 | 0 | 0.000 | [0.0, 0.0] | 0.973 | weak | 0.967 |
| C-11 | 1 | 0.000 | [0.0, 0.0] | 0.973 | weak | 0.496 |
| D-11 | 1 | 0.992 | [0.98046875, 1.0] | 0.961 | strong | 0.999 |
| A-22 | 0 | 0.000 | [0.0, 0.0] | 0.965 | weak | 0.138 |
| B-22 | 0 | 0.000 | [0.0, 0.0] | 0.961 | weak | 0.072 |
| C-22 | 1 | 0.000 | [0.0, 0.0] | 0.965 | weak | 0.194 |
| D-22 | 1 | 0.996 | [0.98828125, 1.0] | 0.953 | strong | 0.897 |
| A-33 | 0 | 0.000 | [0.0, 0.0] | 0.957 | weak | 0.006 |
| B-33 | 0 | 0.000 | [0.0, 0.0] | 0.953 | weak | 0.007 |
| C-33 | 1 | 0.000 | [0.0, 0.0] | 0.957 | weak | 0.004 |
| D-33 | 1 | 1.000 | [1.0, 1.0] | 0.957 | strong | 0.156 |
| A-44 | 0 | 0.000 | [0.0, 0.0] | 0.969 | weak | 0.431 |
| B-44 | 0 | 0.000 | [0.0, 0.0] | 0.961 | weak | 0.977 |
| C-44 | 1 | 0.000 | [0.0, 0.0] | 0.969 | weak | 0.763 |
| D-44 | 1 | 1.000 | [1.0, 1.0] | 0.953 | strong | 0.999 |
| A-55 | 0 | 0.000 | [0.0, 0.0] | 0.961 | weak | 0.097 |
| B-55 | 0 | 0.000 | [0.0, 0.0] | 0.953 | weak | 0.090 |
| C-55 | 1 | 0.000 | [0.0, 0.0] | 0.957 | weak | 0.082 |
| D-55 | 1 | 1.000 | [1.0, 1.0] | 0.957 | strong | 0.792 |
| A-66 | 0 | 0.000 | [0.0, 0.0] | 0.949 | weak | 0.043 |
| B-66 | 0 | 0.000 | [0.0, 0.0] | 0.957 | weak | 0.014 |
| C-66 | 1 | 0.000 | [0.0, 0.0] | 0.949 | weak | 0.051 |
| D-66 | 1 | 1.000 | [1.0, 1.0] | 0.957 | strong | 0.540 |

## Limitations

- Six independent seed clusters; intervals are unstable and descriptive.
- Core intervals treat the fitted detector and threshold as fixed.
- C/D marker counts differ and can explain detector score differences.
- No post-hoc exclusions: intermediate and failed adapters remain in rows.
