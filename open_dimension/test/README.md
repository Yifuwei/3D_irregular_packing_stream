# Runners

`run_strip_experiments.py` runs the current open-height experiments and writes numerical results and final placements. `code_launcher.py` is retained as the legacy entry point.

```bash
python open_dimension/test/run_strip_experiments.py --help
```

Options cover datasets, base profiles, piece order, sequence seeds, rotations and optional accessibility checks. Generated outputs are separate from the published paper CSV.
