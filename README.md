# Voxel-based 3D Irregular Packing

Research code and data for irregular packing in tokamak reactor waste management. The framework combines voxel geometry, NFV reuse, accessibility checking, weight/radiation constraints, and constructive and metaheuristic search.

## Contents

- [bin_packing](bin_packing/README.md): fixed-size cubic/cylindrical bins; CA, ILS, GRASP and GRASP×ILS.
- [360 benchmark instances](bin_packing/novel_instance/README.md): fixed calibrated capacities and three sequence seeds.
- [Bin-packing paper results](bin_packing/result/README.md).
- [open_dimension](open_dimension/README.md): open-height constructive packing and benchmark results.

## Setup

Install Python dependencies in an environment compatible with your NVIDIA driver and Numba CUDA:

```bash
python -m pip install -r lib_requirements.txt
python -c "from numba import cuda; print(cuda.is_available())"
```

Dependency versions are unpinned. See each module's README for its launcher. The published instance format preserves decimal capacities; the legacy bin-packing launcher truncates header capacities, so it is not a direct reproduction runner for those calibrated instances.

Historical HPC bundles, diagnostics and tests are stored locally in ignored `archive` directories. They are not included in a fresh clone. Current source files and final paper data are retained. See [LICENSE](LICENSE).
