# Novel benchmark instances

Combining 15 base geometric datasets, two bin shapes (CU/CY), two weight capacity levels (WS/WW), two radiation capacity levels (RS/RW), and three packing-sequence seeds (S1--S3) yields **360 benchmark instances**. Each instance has a unique identifier. For example, `Merged5_CU_WS_RS_S2` denotes Merged5 with a cubic bin, strongly constrained weight and radiation capacities, and the second packing-sequence seed. The calibrated capacities remain fixed throughout the experiments.

## Identifier convention

`<dataset>_<bin shape>_<weight level>_<radiation level>_<sequence seed>.txt`

| Code | Meaning |
|---|---|
| CU | Cubic bin |
| CY | Cylindrical bin |
| WS / WW | Strong / weak weight constraint |
| RS / RW | Strong / weak radiation constraint |
| S1 | Original packing-sequence seed 3 |
| S2 | Original packing-sequence seed 7 |
| S3 | Original packing-sequence seed 13 |

Sequence labels identify the original experiment sequences; files retain the recorded piece order and piece radiation values. They are not newly shuffled. They do not specify the internal stochastic seeds of a metaheuristic.

## File format

Files are UTF-8, tab-delimited text. The first line contains:

```text
bin_shape    (nx, ny, nz)    radiation_capacity    weight_capacity
```

The order of capacity columns is **radiation first, weight second**, following the existing instance format. Capacities are decimal numbers: parse both with `float`, not `int`, to preserve the calibrated values. The legacy launcher casts header capacities to integers; a loader using these files must preserve decimal capacities, as the frozen HPC worker did through its separately supplied calibrated limits.

For a cube, the tuple gives its dimensions. For a cylinder, nx and ny give the horizontal grid dimensions (diameter), and nz gives its height. Dimensions and coordinates use voxel units. Each subsequent line describes one piece in packing order:

```text
geometry_path    piece_volume    piece_radiation    piece_type_id
```

`piece_volume` is the occupied voxel count, used as the weight proxy in these experiments. `piece_radiation` is its recorded radiation load. Repeated piece-type IDs indicate repeated geometry types, not necessarily identical radiation loads.

## Geometry files

Geometry is not duplicated here. Paths retain the existing instance convention: for example, `../Merged/...binvox` resolves under `bin_packing/data/Merged/...binvox`. Strip the leading `../` and resolve against `bin_packing/data`. It is not a literal path relative to this folder. Keep this folder alongside `bin_packing/data` when distributing the benchmark.

## Calibration and provenance

The exported capacities are taken at full available precision from the successful CA sensitivity records in `ejor_unified_ca_20261110_182831_2018857`, rather than recalculated or copied from rounded paper tables. Piece sequences, geometry paths, radiation values, type IDs and container dimensions are copied from that experiment's frozen runtime instances.

Capacities are calibrated separately for each dataset and bin shape. A given weight level has the same capacity across radiation levels and sequence seeds; a given radiation level has the same capacity across weight levels and sequence seeds. The historical five-seed calibration is preserved. No calibration or packing experiments were rerun to create this export.

There are 24 instances per dataset and 180 per bin shape. The set excludes the geometry-only (None/None) experiments.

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

## Export checks

The export checks all 360 identifiers for uniqueness, validates the complete factorial population, preserves every piece row exactly, checks geometry-file availability, verifies successful source records and confirms that capacities stay fixed across the appropriate combinations.
