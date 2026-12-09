# Paper results

Current paper data are retained without changing their numeric values.

| File | Content |
|---|---|
| `Table_3_CA_sensitivity_raw.csv` | CA capacity sensitivity, including geometry-only references |
| `Table_5_full_comparison_raw.csv` | Per-run CA and metaheuristic comparison |
| `Table_B1_nfv_pool_overall.xlsx` | NFV pool evaluation |
| `Table_B3_CA_parameter_testing_raw.csv` | CA parameter comparison |
| `Table_B4_RCL_overall_raw.csv` | RCL selection records |
| `Table_B5_RCL_by_shape_raw.csv` | RCL records for shape-specific reporting |
| `Table_B6_ILS_kick_tuning_raw.csv` | Kick-strength tuning |
| `Table_B7_VACS_raw.csv` | Volume-adjusted comparison |
| `Table_B8_full_comparison_raw.csv` | Records for the unconstrained best-per-dataset table |

For Table 5, average `M` and `M_minus_U_star` within each shape/constraint/algorithm group. Pair runs with CA by dataset, shape, weight level, radiation level and sequence seed; BR is the percentage with strictly fewer bins. Each final setting has 45 runs (15 datasets × 3 seeds).

For Table B8, select `weight_level = none` and `radiation_level = none`, then minimise `M_minus_U_star` across algorithms and seeds within each dataset/shape. These are minima, not means. RCL B4/B5 may contain the same underlying runs; do not concatenate them as independent observations. CA parameter data include labelled historical DBLF aggregates.

`source_file` records historical source locations. Original task files and frozen runtimes are local under `../archive/hpc_results` and are excluded from Git.
