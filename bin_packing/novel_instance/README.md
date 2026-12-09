# 360 benchmark instances

15 datasets × 2 bin shapes × 2 weight levels × 2 radiation levels × 3 sequence seeds = 360 instances. Capacities are calibrated separately by dataset and bin shape and remain fixed across experiments.

`Merged5_CU_WS_RS_S2.txt` means Merged5, cubic bin, strong weight and radiation constraints, and sequence seed 7.

| Code | Meaning |
|---|---|
| CU / CY | Cube / cylinder |
| WS / WW | Strong / weak weight constraint |
| RS / RW | Strong / weak radiation constraint |
| S1 / S2 / S3 | Original sequence seeds 3 / 7 / 13 |

UTF-8, tab-separated format:

```text
bin_shape    (nx, ny, nz)    radiation_capacity    weight_capacity
geometry_path    piece_volume    piece_radiation    piece_type_id
```

Each piece row is in packing order. For cylinders, nx = ny is the diameter and nz is the height. Dimensions use voxel units; occupied volume is the weight proxy. Resolve `../Engine/...binvox` against `bin_packing/data/Engine/...binvox` by removing the leading `../`.

**Parse capacities as floats.** The legacy launcher truncates header limits to integers and is not a direct calibrated benchmark runner. Exports preserve the full available capacity precision, piece order and attributes from the frozen unified-CA experiments; original five-seed calibration is unchanged.

## Dataset names


The suffix `_normal` is omitted from identifiers; other spelling and capitalisation are preserved.

| Identifier dataset | Original dataset |
|---|---|
| `Merged1` | `Merged1_normal` |
| `Merged2` | `Merged2_normal` |
| `Merged3` | `Merged3_normal` |
| `Merged4` | `Merged4_normal` |
| `Merged5` | `Merged5_normal` |
| `St_05_Example3` | `St_05_Example3_normal` |
| `chess` | `chess` |
| `engine` | `engine` |
| `liu` | `liu` |
| `shapesnew` | `shapesnew` |
| `st04_Example2` | `st04_Example2_normal` |
| `st04_Example3` | `st04_Example3_normal` |
| `st04_Example4` | `st04_Example4_normal` |
| `st04_Example5` | `st04_Example5_normal` |
| `st05_e2` | `st05_e2` |
