# membrain-lite

Quick membrane segmentations for cryoET tomograms and distance distributions from 3D particle locations to the nearest membrane. One script, one small 3D U-Net, weights included. The network was trained on masks from [MemBrain v2](https://www.nature.com/articles/s41592-026-03178-8). Not as good as MemBrain but ~20x FASTER! 🚀🚀 (<5 seconds per tomogram)

![One tomogram slice with the MemBrain-seg mask in orange and the membrain-lite mask in blue, for two tomograms](docs/figures/readme_example.jpg)

*Two EMPIAR-13391 tomograms. Top: 3° tilt steps. Bottom: 10° tilt steps. Signal under `--threshold 0.9` removes some of the "dust"

## Install

Python 3.8 or newer.

```bash
cd membrain-lite                  # this folder
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_smoke.py        # CPU only, about a minute
```

## Run

```bash
python scripts/fastmem.py segment TS_001.mrc TS_002.mrc --out masks --png
```

You get `TS_001_membrane.mrc` (0/1 mask, 20 Å voxels), a picture to check, and `summary.csv`.

## Notes:

1. **Density must be dark.** If membranes are *bright* in your tomogram, add `--light`. WarpTools inverts contrast unless you reconstruct with `--dont_invert`, so check. The wrong contrast still gives a mask, just a wrong one. 
2. **Use deconvolved tomograms**, such as WarpTools `reconstruction/deconv`. Raw ones give many false membranes.

Then **look at the `--png` pictures** for a few tomograms before trusting the rest.

## Tips

| You want to | Do this |
|---|---|
| Go faster | Give all tomograms in one command (`*.mrc`); the model loads only once |
| Skip empty ice above and below | `--zrange 100 300` (the mask still covers the full volume) |
| Remove false membranes | `--threshold 0.9` (default 0.7) |
| Find fainter membranes | `--threshold 0.5` |
| Get the mask on the original grid | `--full-res` |
| Try your own cut-offs | `--prob` saves the probability map |
| Run without a GPU | `--device cpu`, about a minute per tomogram on 8 cores |
| Fix a missing or wrong pixel size | `--apix 10` |
| Continue after a stopped run, or add tomograms | Run the same command again; finished tomograms are skipped |
| Redo finished tomograms | `--overwrite` |

Any voxel size up to 20 Å works. Expect more mistakes in noisy tomograms, coarse tilt steps (10°), and tomograms with little membrane. Ice crystals and support-film edges can often be marked as membrane.

## Distance from picks to membranes

```bash
python scripts/fastmem.py segment *.mrc --out masks --picks picks.star
```

This writes `TS_001_pick_distances.csv` for each tomogram and `all_pick_distances.csv` for all of them, in Å; 0 means inside the mask.

- One picks file can cover many tomograms. They are matched by name: `TS_001.tomostar` in the picks file goes with `TS_001.mrc` or `TS_001_10.00Apx.mrc`. If the names differ, run that tomogram alone with `--tomo NAME`.
- New picks? Run the same command with the new file: the masks are reused and the distance files are replaced.
- Picks are a RELION STAR file or a CSV with `x,y,z`, in pixels from the corner of the **full** tomogram.
- If the picks use another pixel size than the tomogram, add `--picks-apix`.

## Poor masks on your data? Train on it

Make masks for 6-14 tomograms with MemBrain-seg or by hand, and list them in `pairs.csv`:

```
tomogram,mask,split
TS_001.mrc,TS_001_mask.mrc,train
TS_002.mrc,TS_002_mask.mrc,test
```

```bash
python scripts/fastmem.py train --pairs pairs.csv --out my_model --init assets/unet_empiar13391_20A.npz --steps 2000
python scripts/fastmem.py segment TS_003.mrc --out masks_new --weights my_model/weights.npz
```

- Use a GPU; it takes a few minutes. Leave out `--init` and `--steps` to train from scratch.
- Never put the same tomogram in both `train` and `test`.
- Training volumes must be at least 960 Å along x, y and z.
- `python scripts/fastmem.py score --pairs pairs.csv` compares masks with your `test` rows.

## More

- All options: `python scripts/fastmem.py segment --help`
- Method, tests and limits: [docs/report.md](docs/report.md)
- Claude Code skill: `mkdir -p ~/.claude/skills && cp -r claude-skill/membrane-fast ~/.claude/skills/`

## Citation and licence

Please cite MemBrain v2, which made the training labels ([doi:10.1038/s41592-026-03178-8](https://doi.org/10.1038/s41592-026-03178-8)), and the training data, EMPIAR-13391 ([doi:10.6019/EMPIAR-13391](https://doi.org/10.6019/EMPIAR-13391)).

Code and weights are public domain ([the Unlicense](LICENSE)): use them for anything. Other people's work we relied on is listed in [THIRD_PARTY.md](THIRD_PARTY.md).
