# Open-height packing

Constructive packing with a fixed rectangular base and variable occupied height. The implementation includes orientation search and optional insertion-accessibility checks.

- [src](src/README.md): geometry and packing core.
- [data](data/Readme.md): voxel datasets and original descriptions.
- [test](test/README.md): current command-line runners.
- [result](result/README.md): paper benchmark data.

```bash
python open_dimension/test/run_strip_experiments.py --help
```

Install the root dependencies and configure CUDA first. Historical methods, outputs and diagnostic material are kept in ignored `archive` directories.
