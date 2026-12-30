# CA strip-packing study on Slurm

Unzip into a shared Linux directory and enter ca30_hpc. No changes to the original project are needed. The bundle includes all inputs. Use within the terms of the ESICUP datasets and original project. Keep the bundle unchanged once a run begins.

    bash submit.sh smoke
    bash submit.sh full

For example, TASK_MEM=16G MAX_PARALLEL=4 bash submit.sh full requests up to four simultaneous GPU tasks. Check MaxRSS on large instances before reducing memory further. Collect older batches with the original checkout because manifest hashes change.

The smoke job uses Shapes, seed 1, both settings, in results/smoke_XXXXXXXX. Expected heights are 66 and 50 with the tested software. Check the logs before submitting the full array. The full command requests 144 tasks, four concurrent by default, followed by a report job. Each task requests one GPU, 4 CPUs, 16 GiB of host RAM and four hours. Verify GPU exclusivity under your site's policy. Specify a single model if supported, for example GRES=gpu:a100:1 bash submit.sh full. No account is assumed. Override PARTITION, ACCOUNT, GRES, TASK_MEM, MAX_PARALLEL, WALLTIME, RESULT_DIR, HPC_MODULE or HPC_ENV as needed. The default partition is gpu, module miniforge and Conda environment packing. Set HPC_MODULE=none and HPC_ENV=none to use an already activated environment. The report job uses the same partition without requesting a GPU. If this is unsupported, run python collect.py results/full_XXXXXXXX manually in the activated environment on an allowed CPU node.

Local software baseline: Python 3.10, NumPy 1.26.4, SciPy 1.15.3, Numba 0.65.1. Also supply compatible CUDA drivers, CUDA toolkit, scikit-image, pandas, matplotlib, plotly, kaleido and line_profiler. The bundle does not install software. It uses relative data paths, whitespace-tolerant BINVOX header parsing and synchronized timing. Original algorithms are unchanged.

## Design

24 ESICUP voxel instances, including 9 Blobs and the full 97-piece Engine. See instances.csv for base dimensions. Height is open. Accessibility is disabled. CA only, height-only scoring, bottom/top candidates, no local search. Fixed orientation uses the input pose. Ten transforms comprise identity and 90, 180 and 270 degrees about each individual axis. Symmetries may produce identical shapes. The same NumPy random permutation is applied in both arms per seed, seeds 1-30. No deterministic sorting trials enter these statistics. Total 1440 measured runs.

Zero-based array task i uses dataset row floor(i/6) in instances.csv and five consecutive seeds starting at 1+5*(i mod 6). Each task runs ten sequential measurements on its allocated GPU. Fixed goes first on odd seeds and second on even seeds. A separate untimed Shapes warm-up precedes the measurements. CUDA synchronization brackets the wall-clock packing interval including object copying and constructor setup, excluding file loading, order generation, independent validation and output. Warm-up does not guarantee every possible JIT specialization. Check equipment and runtime metadata before pooling timings.

## Results and recovery

The collector checks manifests and layout hashes, completion flags, counts, dimensions and paired permutations. It writes all_runs.csv, summary.csv, paired.csv and missing_ids.txt. Summary includes sample SD, mean, best, tied seeds and run times. Mixed GPU models suppress group timing means. Paired heights use voxels. Use only n=30. Every full submission creates a new empty directory under RESULT_DIR (default results) and schedules all 144 tasks. No earlier submission or local measurements are imported. The printed path identifies the batch. If Slurm requeues a task within that same batch, only its own validated checkpoints may be reused. If any IDs are missing, the report is incomplete. Use bash submit.sh full for a completely fresh batch.

The reference CSV uses standard ILS, TS and VNS results from Lamas-Fernandez et al., doi 10.1287/opre.2022.2260, Tables 7-10. These are fixed-orientation references, not universal best-known results. Tables 7-8 use voxels. For Tables 9-10 CA height conversion uses the BINVOX header scale divided by grid edge and requires scale and base verification. Engine has mixed scales and an unresolved base convention. The paired ten-orientation results do not support direct ranking against a 24-orientation reference.
