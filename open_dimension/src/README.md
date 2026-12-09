# Core implementation

- `function_lib.py`, `binvox_rw.py`: geometry, NFV/IFV handling and voxel loading.
- `SCH_iter_ls.py`: placement candidates and scoring.
- `packing_iter_ls.py`, `strip_packing_core.py`: construction and open-height packing.
- `accessibility_witness.py`: sequential insertion-path validation.
- `new_ILS_southampton.py`: retained dependency of the legacy launcher.

Run through `../test/run_strip_experiments.py` or the legacy `../test/code_launcher.py`.
