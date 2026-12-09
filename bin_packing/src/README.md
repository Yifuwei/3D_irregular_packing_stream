# Core implementation

| File | Purpose |
|---|---|
| `function_lib.py` | Voxel geometry, NFV/IFV pools and accessibility |
| `binvox_rw.py` | BINVOX input/output |
| `SCH_iter_ls.py` | Candidate positions and PES scoring |
| `packing_iter_ls.py` | Constructive packing and repacking |
| `new_ILS_southampton.py` | Search controllers |
| `improved_ILS_weight_radio.py` | Shared constrained-search support |
| `improved_GRASP_weight_radio.py` | Randomised construction support |
| `radio_bin_priority.py` | Bin ranking, caches and controller integration |
| `orientation_rcl.py` | RCL construction and selection |
| `ca_parameters.py` | Shared CA defaults |

Use the launcher in `../test`; these modules are not standalone commands.
