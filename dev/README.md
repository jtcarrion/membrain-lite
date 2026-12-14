# Development scripts: a record, not a tool

These scripts made the network and the numbers in `docs/report.md`. They are kept so that readers can see exactly what was done. **They will not run elsewhere**: they need the authors' folder layout, MemBrain masks and pick tables, which are not included. To train on your own data use `scripts/fastmem.py train`.

| File | What it did |
|---|---|
| `mf01_pilot.py` | pilot: sheet filter and first small U-Net, 6 training tomograms |
| `mf02_ours.py` | fixed the train/test split, trained the released network on 28 tomograms, made its test masks |
| `mf03_teamtomo.py`, `mf04_slabs.py` | TeamTomo (easymode) on the same slabs; cutting the slabs |
| `mf05_score.py` | scores against MemBrain, checks that do not use MemBrain, the figure |
| `mf06_bench.sbatch` | ran the benchmark, MemBrain included |
| `mf07_stress.py`, `mf07.sbatch` | stress tests, two retrainings, timing of the released tool |

Only paths, cluster settings and folder names were changed from the originals (`/path/to/...`). The calculations are untouched.
