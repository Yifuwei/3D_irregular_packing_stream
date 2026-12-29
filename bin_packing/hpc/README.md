# Table 6, 10 absolute orientations, full NFV pool
Use a shared Linux filesystem. The login node needs Python 3.10+ and Slurm.
GPU nodes need the existing CUDA packing environment with dependencies in lib_requirements.txt.
Defaults: module miniforge, conda packing. Export HPC_MODULE=none and HPC_ENV=none
before submission if the Python environment is already active. Adjust --partition gpu
and --parallel 6 to match the allocation. Each task requests one GPU, 4 CPU cores,
48 GiB host memory and two hours wall time. Use a homogeneous GPU partition.

From the directory containing table6_pool10.tar.gz run

    tar -xzf table6_pool10.tar.gz
    cd table6/bin_packing/hpc
    python full.py prepare pilot --smoke
    python full.py submit pilot --partition gpu

After the pilot jobs finish run

    python full.py collect pilot

Check eight valid results and pool hits. Then run

    python full.py prepare production
    python full.py submit production --dry-run
    python full.py submit production --partition gpu --parallel 6

After all arrays stop run

    python full.py collect production

Inspect logs and missing.json if collection exits nonzero. Repeat submit on the
same directory only after all previous jobs stop. Only missing/invalid tasks run.
Keep code and inputs unchanged during retries. Use a fresh directory for revisions.
Array chunks of 450 depend on termination of the preceding array, including failures.

The 15 datasets include Engine with caching enabled. No pool-off tasks are generated.
The historical CSV supplies the design and random seeds. For the 90 unconstrained
CA rows without internal seeds, the sequence seed supplies each missing seed.
CA runs once. ILS, GRASP and GRASP-ILS each have 3600 seconds including construction
(9 seconds in pilot). Operations in progress can overshoot. Kick after ceil(N/2)
failures where applicable. Accessibility is enabled in the solver. Postchecks cover
piece coverage, poses, boundaries, overlap, capacities and objective, without an
independent insertion-path replay. Results include placements in results/*.json.
runs.csv contains individual results. summary.csv averages each of 40 cells over
45 runs, with BR the fraction using strictly fewer bins than the matched CA.
The pilot covers only shapesnew, two settings and four algorithms.
