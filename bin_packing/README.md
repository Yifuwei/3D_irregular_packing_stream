# Fixed-size bin packing

Voxel-based packing into cubic and cylindrical bins, with accessibility, weight and radiation constraints. The retained controllers implement CA, ILS, GRASP and GRASP×ILS.

- [src](src/README.md): geometry and search implementation.
- [novel_instance](novel_instance/README.md): 360 calibrated benchmark instances.
- [data](data/Readme.md): voxel geometry and original dataset descriptions.
- [instances](instances/README.md): legacy launcher inputs, including calibration seeds.
- [result](result/README.md): current paper data.
- [test](test/README.md): retained launcher; historical tests are archived.

Both bin shapes use `minimum_aabb_edges_len` and `bottom_top`. The paper experiments use sequence seeds 3, 7 and 13, a 10% RCL tolerance and 75% kick strength. Five-seed calibration references are retained unchanged.

The search objective is `M - U_star`; report mean bin count and paired bin-reduction frequency separately when evaluating practical container savings. VACS multiplies each dataset's objective by its own bin volume before aggregation.

Run from the repository root:

```bash
cd bin_packing/test
python code_launcher.py --help
```

This is the legacy launcher, not the archived HPC reproduction driver. Its header-capacity parser uses integers; preserve decimal capacities when consuming the calibrated benchmark instances.
